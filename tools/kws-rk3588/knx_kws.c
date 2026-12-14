/* Native Android file-based streaming KWS runner, matching the PC settings. */
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "sherpa-c-api.h"

static double seconds(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return ts.tv_sec + ts.tv_nsec / 1e9;
}

static void json_string(const char *s) {
  putchar('"');
  for (const unsigned char *p = (const unsigned char *)s; *p; ++p) {
    if (*p == '"' || *p == '\\') { putchar('\\'); putchar(*p); }
    else if (*p < 32) printf("\\u%04x", *p);
    else putchar(*p);
  }
  putchar('"');
}

typedef struct {
  char *keywords[256];
  int count;
} Events;

static void drain(const SherpaOnnxKeywordSpotter *kws,
                  const SherpaOnnxOnlineStream *stream, Events *events) {
  while (SherpaOnnxIsKeywordStreamReady(kws, stream)) {
    SherpaOnnxDecodeKeywordStream(kws, stream);
    const SherpaOnnxKeywordResult *r = SherpaOnnxGetKeywordResult(kws, stream);
    if (r && r->keyword && *r->keyword) {
      if (events->count == 256) { fprintf(stderr, "Too many keyword events\n"); exit(4); }
      events->keywords[events->count++] = strdup(r->keyword);
      SherpaOnnxResetKeywordStream(kws, stream);
    }
    if (r) SherpaOnnxDestroyKeywordResult(r);
  }
}

int main(int argc, char **argv) {
  if (argc < 4 || argc > 5 ||
      (strcmp(argv[1], "cpu") && strcmp(argv[1], "rknn"))) {
    fprintf(stderr, "Usage: %s cpu|rknn MODEL_DIR MANIFEST.tsv [THREADS]\n", argv[0]);
    return 2;
  }
  const int is_rknn = !strcmp(argv[1], "rknn");
  int threads = argc == 5 ? atoi(argv[4]) : (is_rknn ? 1 : 2);
  if (threads < 1 || threads > 8) return 2;
  if (is_rknn && threads != 1) {
    fprintf(stderr, "RKNN uses this field as a core-mask selector; use 1 for auto.\n");
    return 2;
  }
  char encoder[4096], decoder[4096], joiner[4096], tokens[4096], keywords[4096];
  const char *suffix = is_rknn ? ".rknn" : "-trained-chunk-8-left-64.onnx";
  if (strlen(argv[2]) > 3500) return 2;
  snprintf(encoder, sizeof(encoder), "%s/encoder%s", argv[2], suffix);
  snprintf(decoder, sizeof(decoder), "%s/decoder%s", argv[2], suffix);
  snprintf(joiner, sizeof(joiner), "%s/joiner%s", argv[2], suffix);
  snprintf(tokens, sizeof(tokens), "%s/tokens.txt", argv[2]);
  snprintf(keywords, sizeof(keywords), "%s/keywords_two.txt", argv[2]);
  SherpaOnnxKeywordSpotterConfig config;
  memset(&config, 0, sizeof(config));
  config.feat_config.sample_rate = 16000;
  config.feat_config.feature_dim = 80;
  config.model_config.transducer.encoder = encoder;
  config.model_config.transducer.decoder = decoder;
  config.model_config.transducer.joiner = joiner;
  config.model_config.tokens = tokens;
  config.model_config.provider = argv[1];
  config.model_config.num_threads = threads;
  config.max_active_paths = 4;
  config.num_trailing_blanks = 1;
  config.keywords_score = 1.0f;
  config.keywords_threshold = 0.25f;
  config.keywords_file = keywords;
  double loaded = seconds();
  fprintf(stderr, "sherpa-onnx=%s provider=%s threads=%d\n",
          SherpaOnnxGetVersionStr(), argv[1], threads);
  const SherpaOnnxKeywordSpotter *kws = SherpaOnnxCreateKeywordSpotter(&config);
  if (!kws) return 3;
  fprintf(stderr, "model_load_ms=%.3f\n", 1000 * (seconds() - loaded));
  FILE *manifest = fopen(argv[3], "r");
  if (!manifest) { perror(argv[3]); SherpaOnnxDestroyKeywordSpotter(kws); return 2; }
  float *tail = calloc(10560, sizeof(float));
  if (!tail) return 4;
  char *line = NULL;
  size_t capacity = 0;
  int processed = 0;
  while (getline(&line, &capacity, manifest) > 0) {
    line[strcspn(line, "\r\n")] = 0;
    if (!*line || *line == '#') continue;
    char *path = strchr(line, '\t');
    if (!path) { fprintf(stderr, "Invalid manifest row\n"); return 2; }
    *path++ = 0;
    char *reference = strchr(path, '\t');
    if (reference) *reference = 0;
    const SherpaOnnxWave *wave = SherpaOnnxReadWave(path);
    if (!wave || wave->sample_rate != 16000) {
      fprintf(stderr, "Expected mono PCM16 WAV at 16 kHz: %s\n", path);
      return 4;
    }
    const double started = seconds();
    const SherpaOnnxOnlineStream *stream = SherpaOnnxCreateKeywordStream(kws);
    if (!stream) return 4;
    Events events = {0};
    for (int pos = 0; pos < wave->num_samples; pos += 1280) {
      int n = wave->num_samples - pos;
      if (n > 1280) n = 1280;
      SherpaOnnxOnlineStreamAcceptWaveform(stream, 16000, wave->samples + pos, n);
      drain(kws, stream, &events);
    }
    SherpaOnnxOnlineStreamAcceptWaveform(stream, 16000, tail, 10560);
    SherpaOnnxOnlineStreamInputFinished(stream);
    drain(kws, stream, &events);
    const double elapsed = seconds() - started;
    const double duration = wave->num_samples / 16000.0;
    printf("{\"id\":"); json_string(line);
    printf(",\"provider\":"); json_string(argv[1]);
    printf(",\"events\":[");
    for (int i = 0; i < events.count; ++i) {
      if (i) putchar(',');
      json_string(events.keywords[i]); free(events.keywords[i]);
    }
    printf("],\"audio_s\":%.6f,\"decode_ms\":%.3f,\"rtf\":%.6f}\n",
           duration, elapsed * 1000, duration ? elapsed / duration : 0);
    fflush(stdout);
    SherpaOnnxDestroyOnlineStream(stream);
    SherpaOnnxFreeWave(wave);
    if (++processed % 20 == 0) fprintf(stderr, "processed=%d\n", processed);
  }
  free(line); free(tail); fclose(manifest);
  SherpaOnnxDestroyKeywordSpotter(kws);
  return 0;
}
