#define NOMINMAX
#include <windows.h>
#include "mex.h"
#include "hailo/device.hpp"
#include "hailo/vdevice.hpp"
#include "hailo/infer_model.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

using namespace hailort;

static void check(hailo_status status, const char *operation)
{
    if (status != HAILO_SUCCESS) {
        const char *message = hailo_get_status_message(status);
        throw std::runtime_error(std::string(operation) + ": " +
            (message ? message : "unknown status") + " (" + std::to_string(status) + ")");
    }
}

template<typename T>
static T get(Expected<T> value, const char *operation)
{
    check(value.status(), operation);
    return value.release();
}

static std::string text(const mxArray *value)
{
    if (!value || !mxIsChar(value) || mxGetM(value) > 1)
        throw std::invalid_argument("Expected a character row vector.");
    std::unique_ptr<char, decltype(&mxFree)> result(mxArrayToUTF8String(value), &mxFree);
    if (!result) throw std::runtime_error("Text conversion failed.");
    return result.get();
}

static std::vector<std::string> names(const mxArray *value)
{
    if (!mxIsCell(value)) throw std::invalid_argument("Stream names must be a cell array.");
    std::vector<std::string> result;
    for (size_t i = 0; i < mxGetNumberOfElements(value); ++i)
        result.push_back(text(mxGetCell(value, i)));
    if (result.empty()) throw std::invalid_argument("Stream names cannot be empty.");
    return result;
}

struct PageFree { void operator()(void *p) const { if (p) VirtualFree(p, 0, MEM_RELEASE); } };
using Page = std::unique_ptr<void, PageFree>;

static Page allocate(size_t bytes)
{
    Page result(VirtualAlloc(nullptr, bytes, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE));
    if (!result) throw std::runtime_error("Could not allocate Hailo buffer.");
    return result;
}

static std::vector<std::string> scan()
{
    auto devices = get(Device::scan(), "Scan devices");
    std::vector<std::string> compatible;
    for (const auto &id : devices) {
        auto device = get(Device::create(id), "Open device");
        if (get(device->get_architecture(), "Identify device") == HAILO_ARCH_HAILO10H)
            compatible.push_back(id);
    }
    return compatible;
}

static void run(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    if (nrhs == 1 && text(prhs[0]) == "scan") {
        if (nlhs != 1) throw std::invalid_argument("Scan requires one output.");
        auto devices = scan();
        plhs[0] = mxCreateCellMatrix(1, devices.size());
        for (size_t i = 0; i < devices.size(); ++i)
            mxSetCell(plhs[0], i, mxCreateString(devices[i].c_str()));
        return;
    }
    if (nrhs != 5 || nlhs < 1 || nlhs > 2)
        throw std::invalid_argument("Expected HEF, device ID, input names, input arrays, output names.");
    const auto path = text(prhs[0]);
    const auto device_id = text(prhs[1]);
    const auto input_names = names(prhs[2]);
    const auto output_names = names(prhs[4]);
    if (!mxIsCell(prhs[3]) || mxGetNumberOfElements(prhs[3]) != input_names.size())
        throw std::invalid_argument("Supply one single array per input stream.");
    const auto devices = scan();
    if (std::find(devices.begin(), devices.end(), device_id) == devices.end())
        throw std::invalid_argument("Requested Hailo-10H device was not found.");
    auto device = get(VDevice::create(std::vector<std::string>{device_id}), "Create VDevice");
    auto model = get(device->create_infer_model(path), "Load HEF");
    if (model->inputs().size() != input_names.size() || model->outputs().size() != output_names.size())
        throw std::invalid_argument("HEF stream count does not match mapping.");
    std::vector<Page> input_buffers, output_buffers;
    std::vector<size_t> input_sizes, output_sizes;
    std::vector<hailo_quant_info_t> quantization;
    std::vector<size_t> clipped(input_names.size(), 0);
    size_t tasks = 0;
    for (size_t i = 0; i < input_names.size(); ++i) {
        auto stream = get(model->input(input_names[i]), "Get input stream");
        stream.set_format_type(HAILO_FORMAT_TYPE_FLOAT32);
        auto quant = stream.get_quant_infos();
        if (quant.size() != 1 || !std::isfinite(quant[0].qp_scale) || quant[0].qp_scale <= 0 ||
            !std::isfinite(quant[0].qp_zp))
            throw std::runtime_error("Invalid input quantization metadata.");
        quantization.push_back(quant[0]);
        size_t bytes = stream.get_frame_size();
        const mxArray *array = mxGetCell(prhs[3], i);
        if (!array || !mxIsSingle(array) || mxIsComplex(array) || mxIsSparse(array) ||
            mxGetM(array) * sizeof(float) != bytes || mxGetN(array) == 0)
            throw std::invalid_argument("Input array must be single [stream elements, tasks].");
        if (i == 0) tasks = mxGetN(array);
        if (mxGetN(array) != tasks) throw std::invalid_argument("Input task counts differ.");
        input_sizes.push_back(bytes);
        input_buffers.push_back(allocate(bytes));
    }
    for (const auto &name : output_names) {
        auto stream = get(model->output(name), "Get output stream");
        stream.set_format_type(HAILO_FORMAT_TYPE_FLOAT32);
        size_t bytes = stream.get_frame_size();
        if (bytes % sizeof(float)) throw std::runtime_error("Invalid output frame size.");
        output_sizes.push_back(bytes);
        output_buffers.push_back(allocate(bytes));
    }
    auto configured = get(model->configure(), "Configure HEF");
    auto bindings = get(configured.create_bindings(), "Create bindings");
    for (size_t i = 0; i < input_names.size(); ++i)
        check(get(bindings.input(input_names[i]), "Get input binding").set_buffer(
            MemoryView(input_buffers[i].get(), input_sizes[i])), "Bind input");
    for (size_t i = 0; i < output_names.size(); ++i)
        check(get(bindings.output(output_names[i]), "Get output binding").set_buffer(
            MemoryView(output_buffers[i].get(), output_sizes[i])), "Bind output");
    plhs[0] = mxCreateCellMatrix(1, output_names.size());
    for (size_t i = 0; i < output_names.size(); ++i)
        mxSetCell(plhs[0], i, mxCreateNumericMatrix(output_sizes[i] / sizeof(float),
                                                   tasks, mxSINGLE_CLASS, mxREAL));
    for (size_t task = 0; task < tasks; ++task) {
        for (size_t i = 0; i < input_names.size(); ++i) {
            const auto source = static_cast<const char *>(mxGetData(mxGetCell(prhs[3], i)));
            const auto values = reinterpret_cast<const float *>(source + task * input_sizes[i]);
            for (size_t j = 0; j < input_sizes[i] / sizeof(float); ++j) {
                if (!std::isfinite(values[j])) throw std::invalid_argument("Nonfinite input.");
                double quantized = std::nearbyint(values[j] / quantization[i].qp_scale + quantization[i].qp_zp);
                if (quantized < 0 || quantized > 255) ++clipped[i];
            }
            std::memcpy(input_buffers[i].get(), source + task * input_sizes[i], input_sizes[i]);
        }
        check(configured.run(bindings, std::chrono::seconds(30)), "Run inference");
        for (size_t i = 0; i < output_names.size(); ++i) {
            auto destination = static_cast<char *>(mxGetData(mxGetCell(plhs[0], i)));
            std::memcpy(destination + task * output_sizes[i], output_buffers[i].get(), output_sizes[i]);
        }
        if (nlhs == 2) {
            plhs[1] = mxCreateDoubleMatrix(2, input_names.size(), mxREAL);
            auto stats = mxGetDoubles(plhs[1]);
            for (size_t i = 0; i < input_names.size(); ++i) {
                stats[2 * i] = static_cast<double>(clipped[i]);
                stats[2 * i + 1] = static_cast<double>(tasks * input_sizes[i] / sizeof(float));
            }
        }
    }
}

void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    char message[2048] = {};
    try { run(nlhs, plhs, nrhs, prhs); return; }
    catch (const std::exception &error) { std::snprintf(message, sizeof(message), "%s", error.what()); }
    mexErrMsgIdAndTxt("tabdpt:HailoRuntime", "%s", message);
}
