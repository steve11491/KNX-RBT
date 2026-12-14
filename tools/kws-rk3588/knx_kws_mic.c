/* Live USB ALSA capture -> stateful 48k/16k resampling -> streaming KWS. */
#define _POSIX_C_SOURCE 200809L
#include <inttypes.h>
#include <math.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "tinyalsa-asoundlib.h"
#include "sherpa-c-api.h"

static volatile sig_atomic_t running = 1;
static void stop_capture(int sig) { (void)sig; running = 0; }
static double now(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return ts.tv_sec + ts.tv_nsec / 1e9;
}
static void json_string(const char *s) {
  putchar('"');
  for (const unsigned char *p=(const unsigned char *)s; *p; ++p) {
    if (*p=='"' || *p=='\\') { putchar('\\'); putchar(*p); }
    else if (*p<32) printf("\\u%04x",*p);
    else putchar(*p);
  }
  putchar('"');
}
static void drain(const SherpaOnnxKeywordSpotter *kws,
                  const SherpaOnnxOnlineStream *stream, double audio_seconds,
                  int *wake_count) {
  while (SherpaOnnxIsKeywordStreamReady(kws,stream)) {
    SherpaOnnxDecodeKeywordStream(kws,stream);
    const SherpaOnnxKeywordResult *r=SherpaOnnxGetKeywordResult(kws,stream);
    if (r && r->keyword && *r->keyword) {
      printf("{\"type\":\"wake\",\"keyword\":"); json_string(r->keyword);
      printf(",\"audio_s\":%.3f,\"event_index\":%d}\n",audio_seconds,++*wake_count);
      fflush(stdout);
      SherpaOnnxResetKeywordStream(kws,stream);
    }
    if (r) SherpaOnnxDestroyKeywordResult(r);
  }
}

int main(int argc,char **argv) {
  if (argc!=5) {
    fprintf(stderr,"Usage: %s MODEL_DIR ALSA_CARD PCM_DEVICE SECONDS(0=unlimited)\n",argv[0]);
    return 2;
  }
  const int card=atoi(argv[2]), device=atoi(argv[3]), duration=atoi(argv[4]);
  if (card<0 || device<0 || duration<0 || strlen(argv[1])>3500) return 2;
  struct sigaction action;
  memset(&action,0,sizeof(action));
  action.sa_handler=stop_capture;
  sigaction(SIGINT,&action,NULL); sigaction(SIGTERM,&action,NULL);
  setvbuf(stdout,NULL,_IOLBF,0);
  char encoder[4096],decoder[4096],joiner[4096],tokens[4096],keywords[4096];
  snprintf(encoder,sizeof(encoder),"%s/encoder-trained-chunk-8-left-64.onnx",argv[1]);
  snprintf(decoder,sizeof(decoder),"%s/decoder-trained-chunk-8-left-64.onnx",argv[1]);
  snprintf(joiner,sizeof(joiner),"%s/joiner-trained-chunk-8-left-64.onnx",argv[1]);
  snprintf(tokens,sizeof(tokens),"%s/tokens.txt",argv[1]);
  snprintf(keywords,sizeof(keywords),"%s/keywords_two.txt",argv[1]);
  SherpaOnnxKeywordSpotterConfig config;
  memset(&config,0,sizeof(config));
  config.feat_config.sample_rate=16000; config.feat_config.feature_dim=80;
  config.model_config.transducer.encoder=encoder;
  config.model_config.transducer.decoder=decoder;
  config.model_config.transducer.joiner=joiner;
  config.model_config.tokens=tokens; config.model_config.provider="cpu";
  config.model_config.num_threads=2;
  config.max_active_paths=4; config.num_trailing_blanks=1;
  config.keywords_score=1.0f; config.keywords_threshold=0.25f;
  config.keywords_file=keywords;
  const SherpaOnnxKeywordSpotter *kws=SherpaOnnxCreateKeywordSpotter(&config);
  if (!kws) return 3;
  const SherpaOnnxOnlineStream *stream=SherpaOnnxCreateKeywordStream(kws);
  const SherpaOnnxLinearResampler *resampler=SherpaOnnxCreateLinearResampler(48000,16000,7920.0f,6);
  if (!stream || !resampler) return 3;
  struct pcm_config capture;
  memset(&capture,0,sizeof(capture));
  capture.channels=1; capture.rate=48000; capture.period_size=960;
  capture.period_count=4; capture.format=PCM_FORMAT_S16_LE;
  struct pcm *pcm=pcm_open((unsigned)card,(unsigned)device,PCM_IN,&capture);
  if (!pcm || !pcm_is_ready(pcm)) {
    fprintf(stderr,"USB capture open failed: %s\n",pcm ? pcm_get_error(pcm) : "null handle");
    if (pcm) pcm_close(pcm);
    return 4;
  }
  printf("{\"type\":\"listening\",\"card\":%d,\"device\":%d,\"capture_hz\":48000,\"model_hz\":16000,\"channels\":1,\"duration_s\":%d,\"raw_audio_saved\":false}\n",card,device,duration);
  enum { FRAMES=3840 };
  int16_t pcm16[FRAMES]; float input[FRAMES];
  int64_t captured=0,resampled=0,window_frames=0,clipped=0;
  double square_sum=0,peak=0,processing=0;
  int wakes=0,exit_code=0;
  const double started=now();
  while (running && (!duration || now()-started<duration)) {
    if (pcm_read(pcm,pcm16,sizeof(pcm16))) {
      if (running) { fprintf(stderr,"USB capture read failed: %s\n",pcm_get_error(pcm)); exit_code=5; }
      break;
    }
    const double processing_started=now();
    for (int i=0;i<FRAMES;++i) {
      input[i]=pcm16[i]/32768.0f;
      double v=fabs(input[i]); if (v>peak) peak=v;
      square_sum+=input[i]*input[i]; clipped+=v>=0.999;
    }
    captured+=FRAMES; window_frames+=FRAMES;
    const SherpaOnnxResampleOut *out=SherpaOnnxLinearResamplerResample(resampler,input,FRAMES,0);
    if (!out) { exit_code=6; break; }
    resampled+=out->n;
    SherpaOnnxOnlineStreamAcceptWaveform(stream,16000,out->samples,out->n);
    SherpaOnnxLinearResamplerResampleFree(out);
    drain(kws,stream,captured/48000.0,&wakes);
    processing+=now()-processing_started;
    if (window_frames>=96000) {
      double rms=sqrt(square_sum/window_frames);
      printf("{\"type\":\"level\",\"audio_s\":%.2f,\"rms_dbfs\":%.2f,\"peak\":%.5f,\"clipped_fraction\":%.6f,\"processing_rtf\":%.4f,\"wake_count\":%d}\n",
             captured/48000.0,rms>1e-6 ? 20*log10(rms) : -120.0,peak,
             (double)clipped/window_frames,processing/(captured/48000.0),wakes);
      window_frames=0; square_sum=0; peak=0; clipped=0;
    }
  }
  pcm_close(pcm);
  const SherpaOnnxResampleOut *last=SherpaOnnxLinearResamplerResample(resampler,NULL,0,1);
  if (last) {
    resampled+=last->n;
    if (last->n) SherpaOnnxOnlineStreamAcceptWaveform(stream,16000,last->samples,last->n);
    SherpaOnnxLinearResamplerResampleFree(last);
  }
  float tail[10560]={0};
  SherpaOnnxOnlineStreamAcceptWaveform(stream,16000,tail,10560);
  SherpaOnnxOnlineStreamInputFinished(stream);
  drain(kws,stream,captured/48000.0,&wakes);
  printf("{\"type\":\"stopped\",\"audio_s\":%.3f,\"captured_frames\":%" PRId64 ",\"resampled_frames\":%" PRId64 ",\"wake_count\":%d,\"exit_code\":%d}\n",captured/48000.0,captured,resampled,wakes,exit_code);
  SherpaOnnxDestroyLinearResampler(resampler);
  SherpaOnnxDestroyOnlineStream(stream);
  SherpaOnnxDestroyKeywordSpotter(kws);
  return exit_code;
}
