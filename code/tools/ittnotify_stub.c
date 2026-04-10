#include <stdint.h>
int iJIT_IsProfilingActive(void) { return 0; }
uint32_t iJIT_GetNewMethodID(void) { return 0; }
void iJIT_NotifyEvent(int eventType, void *eventData) {
  (void)eventType;
  (void)eventData;
}

