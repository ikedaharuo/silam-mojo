/* LD_PRELOAD=libnodump.so: the process is non-dumpable, so a crash does not write a WSL crash dump
   (C:\Users\...\AppData\Local\Temp\wsl-crashes, tens of GB for SILAM). */
#include <sys/prctl.h>
__attribute__((constructor)) static void nodump(void) { prctl(PR_SET_DUMPABLE, 0, 0, 0, 0); }
