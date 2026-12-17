"""仅采集本进程资源，不读取请求、凭证或业务数据。"""

import os
import threading


def resources():
    values={'process_python_threads':threading.active_count()}
    if os.name=='nt':
        import ctypes
        from ctypes import wintypes
        class Memory(ctypes.Structure):
            _fields_=[('cb',wintypes.DWORD),('PageFaultCount',wintypes.DWORD)]+[(key,ctypes.c_size_t) for key in
                ('PeakWorkingSetSize','WorkingSetSize','QuotaPeakPagedPoolUsage','QuotaPagedPoolUsage',
                 'QuotaPeakNonPagedPoolUsage','QuotaNonPagedPoolUsage','PagefileUsage','PeakPagefileUsage')]
        kernel=ctypes.WinDLL('kernel32',use_last_error=True)
        kernel.GetCurrentProcess.restype=wintypes.HANDLE
        handle=kernel.GetCurrentProcess()
        memory=Memory();memory.cb=ctypes.sizeof(memory)
        info=ctypes.WinDLL('psapi',use_last_error=True).GetProcessMemoryInfo
        info.argtypes=[wintypes.HANDLE,ctypes.POINTER(Memory),wintypes.DWORD]
        if info(handle,ctypes.byref(memory),memory.cb): values['process_rss_bytes']=memory.WorkingSetSize
        count=wintypes.DWORD()
        kernel.GetProcessHandleCount.argtypes=[wintypes.HANDLE,ctypes.POINTER(wintypes.DWORD)]
        if kernel.GetProcessHandleCount(handle,ctypes.byref(count)): values['process_handles']=count.value
    elif os.path.exists('/proc/self/statm'):
        with open('/proc/self/statm') as stream:
            values['process_rss_bytes']=int(stream.read().split()[1])*os.sysconf('SC_PAGE_SIZE')
        values['process_open_fds']=len(os.listdir('/proc/self/fd'))
    return values
