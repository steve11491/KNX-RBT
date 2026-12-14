#ifndef KNX_COMMAND_FRONTEND_H
#define KNX_COMMAND_FRONTEND_H
#include <stdint.h>
/* 16 kHz float PCM -> Whisper base log-mel [80,800], 1..400 valid tokens.
 * Returns 0 on success, 1 on silence, negative on invalid/overlong input. */
int command_mel(const float *pcm, int count, const float *filters,
                float *mel, int64_t *length);
#endif
