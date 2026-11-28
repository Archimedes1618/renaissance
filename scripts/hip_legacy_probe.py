import ctypes, os
for dll in [r"C:\Windows\System32\amdhip64.dll"]:
    try:
        h = ctypes.WinDLL(dll)
        n = ctypes.c_int(-1)
        rc = h.hipGetDeviceCount(ctypes.byref(n))
        print(dll, "rc=", rc, "count=", n.value)
        rv = ctypes.c_int(0); h.hipRuntimeGetVersion(ctypes.byref(rv)); print("runtime version", rv.value)
        for i in range(max(0, n.value)):
            buf = ctypes.create_string_buffer(256)
            h.hipDeviceGetName(buf, 256, i); print(" dev", i, buf.value.decode(errors="ignore"))
    except Exception as e:
        print(dll, "ERR", e)