#include <jni.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "onnxruntime_c_api.h"
#include "sherpa-c-api.h"
#include "command_frontend.h"

typedef struct {
  const OrtApi *api;OrtEnv *env;OrtSession *session;OrtMemoryInfo *memory;
  const SherpaOnnxLinearResampler *resampler;
  float filters[80*201];
} Commands;

static void error(JNIEnv *env,const char *message){(*env)->ThrowNew(env,(*env)->FindClass(env,"java/lang/IllegalStateException"),message);}
static int checked(JNIEnv *env,Commands *ctx,OrtStatus *status){
  if(!status)return 1;error(env,ctx->api->GetErrorMessage(status));ctx->api->ReleaseStatus(status);return 0;
}
static void release(Commands *ctx){
  if(!ctx)return;
  if(ctx->resampler)SherpaOnnxDestroyLinearResampler(ctx->resampler);
  if(ctx->memory)ctx->api->ReleaseMemoryInfo(ctx->memory);
  if(ctx->session)ctx->api->ReleaseSession(ctx->session);
  if(ctx->env)ctx->api->ReleaseEnv(ctx->env);free(ctx);
}

JNIEXPORT jlong JNICALL Java_com_knx_wakeupdemo_NativeCommands_create(JNIEnv *env,jclass cls,jstring directory){
  (void)cls;Commands *ctx=calloc(1,sizeof(Commands));if(!ctx){error(env,"Command allocation failed");return 0;}
  ctx->api=OrtGetApiBase()->GetApi(ORT_API_VERSION);
  if(!ctx->api){free(ctx);error(env,"Incompatible ONNX Runtime");return 0;}
  const char *dir=(*env)->GetStringUTFChars(env,directory,NULL);char path[1200];OrtSessionOptions *opts=NULL;
  if(!dir){release(ctx);return 0;}
  if(strlen(dir)>1000){(*env)->ReleaseStringUTFChars(env,directory,dir);release(ctx);error(env,"Command path too long");return 0;}
  snprintf(path,sizeof(path),"%s/mel_filters.bin",dir);FILE *f=fopen(path,"rb");
  int valid=f && fread(ctx->filters,sizeof(float),80*201,f)==80*201;if(f)fclose(f);
  snprintf(path,sizeof(path),"%s/commands.onnx",dir);(*env)->ReleaseStringUTFChars(env,directory,dir);
  if(!valid){release(ctx);error(env,"Missing command mel filters");return 0;}
  if(!checked(env,ctx,ctx->api->CreateEnv(ORT_LOGGING_LEVEL_WARNING,"knx-commands",&ctx->env)) ||
     !checked(env,ctx,ctx->api->CreateSessionOptions(&opts)))goto failed;
  if(!checked(env,ctx,ctx->api->SetIntraOpNumThreads(opts,4)) ||
     !checked(env,ctx,ctx->api->SetInterOpNumThreads(opts,1)) ||
     !checked(env,ctx,ctx->api->SetSessionGraphOptimizationLevel(opts,ORT_ENABLE_ALL)) ||
     !checked(env,ctx,ctx->api->CreateSession(ctx->env,path,opts,&ctx->session)))goto failed;
  ctx->api->ReleaseSessionOptions(opts);opts=NULL;
  if(!checked(env,ctx,ctx->api->CreateCpuMemoryInfo(OrtArenaAllocator,OrtMemTypeDefault,&ctx->memory)))goto failed;
  ctx->resampler=SherpaOnnxCreateLinearResampler(48000,16000,7920.f,6);
  if(!ctx->resampler){error(env,"Command resampler initialization failed");goto failed;}
  return (jlong)(intptr_t)ctx;
failed:
  if(opts)ctx->api->ReleaseSessionOptions(opts);release(ctx);return 0;
}

JNIEXPORT jfloatArray JNICALL Java_com_knx_wakeupdemo_NativeCommands_resample(JNIEnv *env,jclass cls,jlong handle,jshortArray samples,jint count){
  (void)cls;Commands *ctx=(Commands *)(intptr_t)handle;
  if(!ctx||count<1||count>8192||count>(*env)->GetArrayLength(env,samples)){error(env,"Invalid command PCM");return NULL;}
  jshort *pcm=(*env)->GetShortArrayElements(env,samples,NULL);if(!pcm)return NULL;
  float normalized[8192];for(int i=0;i<count;i++)normalized[i]=pcm[i]/32768.f;
  (*env)->ReleaseShortArrayElements(env,samples,pcm,JNI_ABORT);
  const SherpaOnnxResampleOut *out=SherpaOnnxLinearResamplerResample(ctx->resampler,normalized,count,0);
  if(!out){error(env,"Command resampling failed");return NULL;}
  jfloatArray result=(*env)->NewFloatArray(env,out->n);
  if(result)(*env)->SetFloatArrayRegion(env,result,0,out->n,out->samples);
  SherpaOnnxLinearResamplerResampleFree(out);return result;
}

JNIEXPORT jfloatArray JNICALL Java_com_knx_wakeupdemo_NativeCommands_classify(JNIEnv *env,jclass cls,jlong handle,jfloatArray samples){
  (void)cls;Commands *ctx=(Commands *)(intptr_t)handle;int count=(*env)->GetArrayLength(env,samples);
  if(!ctx||count<1||count>160000){error(env,"Invalid command length");return NULL;}
  float *mel=malloc(80*800*sizeof(float));if(!mel){error(env,"Mel allocation failed");return NULL;}
  jfloat *pcm=(*env)->GetFloatArrayElements(env,samples,NULL);if(!pcm){free(mel);return NULL;}
  int64_t length;int status=command_mel(pcm,count,ctx->filters,mel,&length);
  (*env)->ReleaseFloatArrayElements(env,samples,pcm,JNI_ABORT);
  float probabilities[7]={0,0,0,0,0,0,1};
  OrtValue *input=NULL,*lens=NULL,*output=NULL;
  if(status<0){free(mel);error(env,"Invalid or overlong command audio");return NULL;}
  if(status==0){
    int64_t shape[3]={1,80,800},len_shape[1]={1};
    if(!checked(env,ctx,ctx->api->CreateTensorWithDataAsOrtValue(ctx->memory,mel,80*800*sizeof(float),shape,3,ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,&input)) ||
       !checked(env,ctx,ctx->api->CreateTensorWithDataAsOrtValue(ctx->memory,&length,sizeof(length),len_shape,1,ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64,&lens)))goto cleanup;
    const char *names[2]={"mel","length"},*outs[1]={"probabilities"};const OrtValue *inputs[2]={input,lens};
    if(!checked(env,ctx,ctx->api->Run(ctx->session,NULL,names,inputs,2,outs,1,&output)))goto cleanup;
    float *values=NULL;if(!checked(env,ctx,ctx->api->GetTensorMutableData(output,(void **)&values)))goto cleanup;
    memcpy(probabilities,values,sizeof(probabilities));
  }
cleanup:
  if(output)ctx->api->ReleaseValue(output);if(lens)ctx->api->ReleaseValue(lens);if(input)ctx->api->ReleaseValue(input);free(mel);
  if((*env)->ExceptionCheck(env))return NULL;
  jfloatArray result=(*env)->NewFloatArray(env,7);if(result)(*env)->SetFloatArrayRegion(env,result,0,7,probabilities);return result;
}

JNIEXPORT void JNICALL Java_com_knx_wakeupdemo_NativeCommands_destroy(JNIEnv *env,jclass cls,jlong handle){(void)env;(void)cls;release((Commands *)(intptr_t)handle);}
