#include <jni.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "sherpa-c-api.h"

typedef struct {
  const SherpaOnnxKeywordSpotter *kws;
  const SherpaOnnxOnlineStream *stream;
  const SherpaOnnxLinearResampler *resampler;
  char encoder[1024],decoder[1024],joiner[1024],tokens[1024],keywords[1024];
  float normalized[8192];
  int64_t samples_seen;
} Context;

static void release_context(Context *ctx) {
  if (!ctx) return;
  if (ctx->stream) SherpaOnnxDestroyOnlineStream(ctx->stream);
  if (ctx->kws) SherpaOnnxDestroyKeywordSpotter(ctx->kws);
  if (ctx->resampler) SherpaOnnxDestroyLinearResampler(ctx->resampler);
  free(ctx);
}
static void fail(JNIEnv *env,const char *message) {
  (*env)->ThrowNew(env,(*env)->FindClass(env,"java/lang/IllegalStateException"),message);
}

JNIEXPORT jlong JNICALL Java_com_knx_wakeupdemo_NativeKws_create(JNIEnv *env,jclass cls,jstring directory) {
  (void)cls;
  const char *path=(*env)->GetStringUTFChars(env,directory,NULL);
  if (!path) return 0;
  if (strlen(path)>800) { (*env)->ReleaseStringUTFChars(env,directory,path); fail(env,"Model path too long"); return 0; }
  Context *ctx=calloc(1,sizeof(Context));
  if (!ctx) { (*env)->ReleaseStringUTFChars(env,directory,path); fail(env,"Model allocation failed"); return 0; }
  snprintf(ctx->encoder,sizeof(ctx->encoder),"%s/encoder-trained-chunk-8-left-64.onnx",path);
  snprintf(ctx->decoder,sizeof(ctx->decoder),"%s/decoder-trained-chunk-8-left-64.onnx",path);
  snprintf(ctx->joiner,sizeof(ctx->joiner),"%s/joiner-trained-chunk-8-left-64.onnx",path);
  snprintf(ctx->tokens,sizeof(ctx->tokens),"%s/tokens.txt",path);
  snprintf(ctx->keywords,sizeof(ctx->keywords),"%s/keywords_two.txt",path);
  (*env)->ReleaseStringUTFChars(env,directory,path);
  SherpaOnnxKeywordSpotterConfig config;
  memset(&config,0,sizeof(config));
  config.feat_config.sample_rate=16000; config.feat_config.feature_dim=80;
  config.model_config.transducer.encoder=ctx->encoder;
  config.model_config.transducer.decoder=ctx->decoder;
  config.model_config.transducer.joiner=ctx->joiner;
  config.model_config.tokens=ctx->tokens;
  config.model_config.provider="cpu"; config.model_config.num_threads=2;
  config.max_active_paths=4; config.num_trailing_blanks=1;
  config.keywords_score=1.0f; config.keywords_threshold=0.25f;
  config.keywords_file=ctx->keywords;
  ctx->kws=SherpaOnnxCreateKeywordSpotter(&config);
  if (ctx->kws) ctx->stream=SherpaOnnxCreateKeywordStream(ctx->kws);
  ctx->resampler=SherpaOnnxCreateLinearResampler(48000,16000,7920.0f,6);
  if (!ctx->kws || !ctx->stream || !ctx->resampler) {
    release_context(ctx); fail(env,"Wake model initialization failed"); return 0;
  }
  return (jlong)(intptr_t)ctx;
}

JNIEXPORT jstring JNICALL Java_com_knx_wakeupdemo_NativeKws_accept(JNIEnv *env,jclass cls,jlong handle,jshortArray samples,jint count) {
  (void)cls;
  Context *ctx=(Context *)(intptr_t)handle;
  if (!ctx || count<1 || count>8192 || count>(*env)->GetArrayLength(env,samples)) {
    fail(env,"Invalid PCM input"); return NULL;
  }
  jshort *pcm=(*env)->GetShortArrayElements(env,samples,NULL);
  if (!pcm) return NULL;
  for (int i=0;i<count;++i) ctx->normalized[i]=pcm[i]/32768.0f;
  (*env)->ReleaseShortArrayElements(env,samples,pcm,JNI_ABORT);
  const SherpaOnnxResampleOut *out=SherpaOnnxLinearResamplerResample(ctx->resampler,ctx->normalized,count,0);
  if (!out) { fail(env,"Resampling failed"); return NULL; }
  SherpaOnnxOnlineStreamAcceptWaveform(ctx->stream,16000,out->samples,out->n);
  ctx->samples_seen+=out->n;
  SherpaOnnxLinearResamplerResampleFree(out);
  char events[1024]={0}; size_t used=0;
  while (SherpaOnnxIsKeywordStreamReady(ctx->kws,ctx->stream)) {
    SherpaOnnxDecodeKeywordStream(ctx->kws,ctx->stream);
    const SherpaOnnxKeywordResult *result=SherpaOnnxGetKeywordResult(ctx->kws,ctx->stream);
    if (result && result->keyword && *result->keyword) {
      size_t size=strlen(result->keyword);
      if (used+size+2>=sizeof(events)) { SherpaOnnxDestroyKeywordResult(result); fail(env,"Too many wake events"); return NULL; }
      if (used) events[used++]='\n';
      double prior=0;
      if(result->timestamps && result->count>0){
        double end=result->start_time+result->timestamps[result->count-1]+0.12;
        prior=(ctx->samples_seen/16000.0-end)*48000;
      }
      int lookback=prior>38400?38400:prior< -5760?-5760:(int)prior;
      snprintf(events,sizeof(events),"%s\t%d",result->keyword,lookback);
      used=strlen(events);
      SherpaOnnxDestroyKeywordResult(result);
      break;
    }
    if (result) SherpaOnnxDestroyKeywordResult(result);
  }
  return used ? (*env)->NewStringUTF(env,events) : NULL;
}

JNIEXPORT void JNICALL Java_com_knx_wakeupdemo_NativeKws_destroy(JNIEnv *env,jclass cls,jlong handle) {
  (void)env; (void)cls; release_context((Context *)(intptr_t)handle);
}

JNIEXPORT void JNICALL Java_com_knx_wakeupdemo_NativeKws_reset(JNIEnv *env,jclass cls,jlong handle) {
  (void)env;(void)cls;Context *ctx=(Context *)(intptr_t)handle;
  if(ctx){
    const SherpaOnnxOnlineStream *fresh=SherpaOnnxCreateKeywordStream(ctx->kws);
    if(!fresh){fail(env,"Wake stream reset failed");return;}
    SherpaOnnxDestroyOnlineStream(ctx->stream);
    ctx->stream=fresh;
    ctx->samples_seen=0;
    /* Do not splice a resampling filter tail from before the command window. */
    if(ctx->resampler)SherpaOnnxDestroyLinearResampler(ctx->resampler);
    ctx->resampler=SherpaOnnxCreateLinearResampler(48000,16000,7920.0f,6);
    if(!ctx->resampler)fail(env,"Wake resampler reset failed");
  }
}
