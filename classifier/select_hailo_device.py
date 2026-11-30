"""Select a Hailo-10H without hiding driver or device errors."""


def select_hailo_device(requested: str | None) -> tuple[str | None, str]:
    try:
        from hailo_platform import Device
    except ModuleNotFoundError as error:
        if error.name != "hailo_platform":
            raise
        if requested is not None:
            raise RuntimeError("HailoRT Python package is required for --device-id") from error
        return None, "HailoRT Python package is not installed"
    devices = Device.scan()
    if requested is not None and requested not in devices:
        raise ValueError("Requested device is not an attached Hailo device")
    candidates = [requested] if requested is not None else devices
    compatible = []
    for candidate in candidates:
        with Device(candidate) as device:
            if str(device.control.identify().device_architecture) == "HAILO10H":
                compatible.append(candidate)
    if requested is not None and not compatible:
        raise ValueError("Requested device is not a Hailo-10H")
    if len(compatible) > 1:
        raise ValueError("Multiple Hailo-10H devices found; specify --device-id")
    if not compatible:
        return None, "No Hailo-10H detected"
    return compatible[0], ""
