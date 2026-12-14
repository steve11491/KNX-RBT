#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "command_frontend.h"
#define PI 3.14159265358979323846
#define FFT 1024
#define SAMPLES 128000

/* Bluestein convolution computes the exact 400-point DFT using radix-2 FFTs. */
static void fft(double *re,double *im,int inverse) {
  for(int i=1,j=0;i<FFT;i++) {
    int bit=FFT>>1;for(;j&bit;bit>>=1)j^=bit;j^=bit;
    if(i<j){double t=re[i];re[i]=re[j];re[j]=t;t=im[i];im[i]=im[j];im[j]=t;}
  }
  for(int n=2;n<=FFT;n<<=1){
    double a=(inverse?2:-2)*PI/n,wr0=cos(a),wi0=sin(a);
    for(int s=0;s<FFT;s+=n){double wr=1,wi=0;
      for(int j=0;j<n/2;j++){
        int p=s+j,q=p+n/2;double tr=wr*re[q]-wi*im[q],ti=wr*im[q]+wi*re[q];
        re[q]=re[p]-tr;im[q]=im[p]-ti;re[p]+=tr;im[p]+=ti;
        double t=wr;wr=t*wr0-wi*wi0;wi=t*wi0+wi*wr0;
      }
    }
  }
  if(inverse)for(int i=0;i<FFT;i++){re[i]/=FFT;im[i]/=FFT;}
}

int command_mel(const float *pcm,int count,const float *filters,float *mel,int64_t *length) {
  if(!pcm||!filters||!mel||!length||count<1||count>160000)return -1;
  double total=0,max_energy=0;
  int frames=(count+319)/320;
  double *energy=calloc((size_t)frames,sizeof(double));
  if(!energy)return -2;
  for(int i=0;i<count;i++){
    if(!isfinite(pcm[i])){free(energy);return -1;}
    double p=(double)pcm[i]*pcm[i];energy[i/320]+=p;total+=p;
  }
  for(int i=0;i<frames;i++){energy[i]=sqrt(energy[i]/320);if(energy[i]>max_energy)max_energy=energy[i];}
  if(sqrt(total/count)<1e-5){free(energy);*length=1;return 1;}
  double threshold=fmax(max_energy*.06,1e-5);int first=-1,last=-1;
  for(int i=0;i<frames;i++)if(energy[i]>threshold){if(first<0)first=i;last=i;}
  free(energy);
  int begin=first<0?0:first*320-1600,end=last<0?count:(last+1)*320+1600;
  if(begin<0)begin=0;if(end>count)end=count;
  int used=end-begin;if(used>SAMPLES)return -3;
  *length=(used+319)/320;if(*length<1)*length=1;
  float *wave=calloc(SAMPLES,sizeof(float));if(!wave)return -2;
  memcpy(wave,pcm+begin,(size_t)used*sizeof(float));
  double cr[400],ci[400],window[400],br[FFT]={0},bi[FFT]={0};
  for(int i=0;i<400;i++){
    double angle=PI*i*i/400;cr[i]=cos(angle);ci[i]=sin(angle);window[i]=.5-.5*cos(2*PI*i/400);
    br[i]=cr[i];bi[i]=ci[i];if(i){br[FFT-i]=cr[i];bi[FFT-i]=ci[i];}
  }
  fft(br,bi,0);float maximum=-1e30f;
  for(int frame=0;frame<800;frame++){
    double ar[FFT]={0},ai[FFT]={0};float power[201];
    for(int i=0;i<400;i++){
      int index=frame*160-200+i;if(index<0)index=-index;if(index>=SAMPLES)index=2*SAMPLES-2-index;
      double value=wave[index]*window[i];ar[i]=value*cr[i];ai[i]=-value*ci[i];
    }
    fft(ar,ai,0);
    for(int i=0;i<FFT;i++){double t=ar[i]*br[i]-ai[i]*bi[i];ai[i]=ar[i]*bi[i]+ai[i]*br[i];ar[i]=t;}
    fft(ar,ai,1);
    for(int k=0;k<201;k++){double re=ar[k]*cr[k]+ai[k]*ci[k],im=ai[k]*cr[k]-ar[k]*ci[k];power[k]=(float)(re*re+im*im);}
    for(int m=0;m<80;m++){
      float sum=0;for(int k=0;k<201;k++)sum+=filters[m*201+k]*power[k];
      float value=log10f(fmaxf(sum,1e-10f));mel[m*800+frame]=value;if(value>maximum)maximum=value;
    }
  }
  free(wave);
  for(int i=0;i<80*800;i++)mel[i]=(fmaxf(mel[i],maximum-8)+4)/4;
  return 0;
}
