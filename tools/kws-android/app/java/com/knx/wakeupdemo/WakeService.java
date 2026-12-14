package com.knx.wakeupdemo;

import android.Manifest;
import android.app.*;
import android.content.*;
import android.content.pm.PackageManager;
import android.media.*;
import android.os.*;
import android.util.AtomicFile;
import java.io.*;
import java.util.*;
import java.util.concurrent.*;
import org.json.*;

public final class WakeService extends Service {
    static final String START="com.knx.wakeupdemo.START", STOP="com.knx.wakeupdemo.STOP";
    private static final String CHANNEL="knx_wake_listener";
    private final Object lock=new Object();
    private final Handler handler=new Handler(Looper.getMainLooper());
    private final IBinder binder=new LocalBinder();
    private final ArrayList<Event> events=new ArrayList<>();
    private volatile boolean keepRunning;
    private volatile AudioRecord audio;
    private Thread worker;
    private String phase="stopped",detail="点击开始，测试 USB 麦克风唤醒",inputName="",routedName="";
    private int xiaoCount,kangCount,revision;
    private double rmsDb=-120,peak,ratio,elapsed;
    private long lastWake;
    private String lastKeyword="";
    private boolean routeConfirmed;
    private PowerManager.WakeLock wakeLock;
    static final String[] LABELS={"血压","血糖","体脂","腰围","血氧","心电图","非指令"};
    private final int[] commandCounts=new int[7];
    private String commandResult="等待功能指令";
    private double commandConfidence,commandMillis;
    private int timeouts,expected=-1,trials,correct;
    private volatile boolean armRequested;

    public final class LocalBinder extends Binder { WakeService service(){ return WakeService.this; } }
    static final class Event {
        final String word; final long time;final String kind;final int classId,expectedId;
        final double confidence,millis,seconds;final float[] probabilities;
        Event(String word,long time){this(word,time,"wake",-1,-1,0,0,0,null);}
        Event(String word,long time,String kind,int cid,int expected,double confidence,double millis,double seconds,float[] probabilities){
            this.word=word;this.time=time;this.kind=kind;this.classId=cid;this.expectedId=expected;
            this.confidence=confidence;this.millis=millis;this.seconds=seconds;this.probabilities=probabilities;
        }
    }
    static final class Snapshot {
        String phase,detail,inputName,routedName,lastKeyword;
        boolean working,recording,usbPresent,routeConfirmed;
        double rmsDb,peak,ratio,elapsed;
        int xiao,kang,revision;
        long lastWake;
        ArrayList<Event> events;
        String commandResult;int[] commandCounts;int timeouts,expected,trials,correct;
        double commandConfidence,commandMillis;
    }
    static boolean usb(AudioDeviceInfo d){
        return d!=null && (d.getType()==AudioDeviceInfo.TYPE_USB_DEVICE || d.getType()==AudioDeviceInfo.TYPE_USB_HEADSET || d.getType()==AudioDeviceInfo.TYPE_USB_ACCESSORY);
    }
    AudioDeviceInfo findUsb(){
        AudioManager manager=(AudioManager)getSystemService(AUDIO_SERVICE);
        for(AudioDeviceInfo d:manager.getDevices(AudioManager.GET_DEVICES_INPUTS)) if(usb(d)) return d;
        return null;
    }
    Snapshot snapshot(){
        AudioDeviceInfo device=findUsb();
        synchronized(lock){
            Snapshot s=new Snapshot();s.phase=phase;s.detail=detail;s.inputName=inputName.isEmpty() && device!=null ? device.getProductName().toString():inputName;
            s.routedName=routedName;s.working=worker!=null;s.recording=audio!=null && !"stopping".equals(phase);s.usbPresent=device!=null;s.routeConfirmed=routeConfirmed;
            s.rmsDb=rmsDb;s.peak=peak;s.ratio=ratio;s.elapsed=elapsed;s.xiao=xiaoCount;s.kang=kangCount;
            s.commandResult=commandResult;s.commandCounts=commandCounts.clone();s.commandConfidence=commandConfidence;s.commandMillis=commandMillis;
            s.timeouts=timeouts;s.expected=expected;s.trials=trials;s.correct=correct;
            s.revision=revision;s.lastWake=lastWake;s.lastKeyword=lastKeyword;s.events=new ArrayList<>(events);return s;
        }
    }
    void clearHistory(){ synchronized(lock){events.clear();xiaoCount=0;kangCount=0;lastWake=0;lastKeyword="";Arrays.fill(commandCounts,0);timeouts=trials=correct=0;commandResult="等待功能指令";commandConfidence=commandMillis=0;revision++;} writeStatus(); }
    void selectExpected(int cid){synchronized(lock){expected=expected==cid?-1:cid;revision++;}}
    void armCommand(){synchronized(lock){if("listening".equals(phase))armRequested=true;}}
    private void event(Event value){events.add(0,value);if(events.size()>80)events.remove(events.size()-1);revision++;}
    private static final class Recognition {
        final float[] probabilities;final double millis;
        Recognition(float[] p,double ms){probabilities=p;millis=ms;}
    }
    private void state(String value,String message){synchronized(lock){phase=value;detail=message;}}

    @Override public void onCreate(){
        super.onCreate();
        restoreHistory();
        NotificationManager manager=(NotificationManager)getSystemService(NOTIFICATION_SERVICE);
        manager.createNotificationChannel(new NotificationChannel(CHANNEL,"语音唤醒监听",NotificationManager.IMPORTANCE_LOW));
        handler.post(dumpState);
    }
    private final Runnable dumpState=new Runnable(){@Override public void run(){writeStatus();handler.postDelayed(this,1000);}};
    @Override public IBinder onBind(Intent intent){return binder;}
    @Override public int onStartCommand(Intent intent,int flags,int startId){
        if(intent!=null && STOP.equals(intent.getAction())){requestStop();return START_NOT_STICKY;}
        startForeground(11,notification("正在准备 USB 麦克风"));
        startCapture();return START_NOT_STICKY;
    }
    private Notification notification(String text){
        PendingIntent open=PendingIntent.getActivity(this,0,new Intent(this,MainActivity.class),PendingIntent.FLAG_UPDATE_CURRENT|PendingIntent.FLAG_IMMUTABLE);
        PendingIntent stop=PendingIntent.getService(this,1,new Intent(this,WakeService.class).setAction(STOP),PendingIntent.FLAG_UPDATE_CURRENT|PendingIntent.FLAG_IMMUTABLE);
        return new Notification.Builder(this,CHANNEL).setContentTitle("康伴语音唤醒").setContentText(text)
            .setSmallIcon(android.R.drawable.ic_btn_speak_now).setContentIntent(open).setOngoing(true)
            .addAction(new Notification.Action.Builder(null,"停止监听",stop).build()).build();
    }
    private void startCapture(){
        synchronized(lock){
            if(worker!=null)return;
            keepRunning=true;armRequested=false;phase="initializing";detail="正在校验并加载唤醒模型";rmsDb=-120;peak=0;elapsed=0;ratio=0;routeConfirmed=false;
            worker=new Thread(this::capture,"KNX-USB-KWS");worker.start();
        }
    }
    public void requestStop(){
        keepRunning=false;
        synchronized(lock){if(worker!=null){phase="stopping";detail="正在停止监听";}}
        AudioRecord current=audio;
        if(current!=null)try{current.stop();}catch(Exception ignored){}
        if(current==null && worker==null){stopForeground(true);stopSelf();}
    }
    private void capture(){
        long engine=0;AudioRecord recorder=null;boolean failed=false;
        try{
            if(checkSelfPermission(Manifest.permission.RECORD_AUDIO)!=PackageManager.PERMISSION_GRANTED)throw new IOException("请先允许麦克风权限");
            AudioDeviceInfo selected=findUsb();if(selected==null)throw new IOException("未找到 USB 麦克风，请连接后重试");
            synchronized(lock){inputName=selected.getProductName().toString();}
            File model=ModelFiles.prepare(this);
            engine=NativeKws.create(model.getAbsolutePath());
            if(!keepRunning)return;
            int minimum=AudioRecord.getMinBufferSize(48000,AudioFormat.CHANNEL_IN_MONO,AudioFormat.ENCODING_PCM_16BIT);
            if(minimum<1)throw new IOException("系统不支持 48kHz 单声道录音");
            AudioManager manager=(AudioManager)getSystemService(AUDIO_SERVICE);
            int source="true".equals(manager.getProperty(AudioManager.PROPERTY_SUPPORT_AUDIO_SOURCE_UNPROCESSED)) ? MediaRecorder.AudioSource.UNPROCESSED : MediaRecorder.AudioSource.VOICE_RECOGNITION;
            recorder=new AudioRecord.Builder().setAudioSource(source)
                .setAudioFormat(new AudioFormat.Builder().setEncoding(AudioFormat.ENCODING_PCM_16BIT).setSampleRate(48000).setChannelMask(AudioFormat.CHANNEL_IN_MONO).build())
                .setBufferSizeInBytes(Math.max(minimum,3840*2*4)).build();
            audio=recorder;
            if(recorder.getState()!=AudioRecord.STATE_INITIALIZED)throw new IOException("无法初始化安卓录音接口");
            if(!recorder.setPreferredDevice(selected))throw new IOException("系统未接受 USB 麦克风路由");
            recorder.startRecording();
            if(recorder.getRecordingState()!=AudioRecord.RECORDSTATE_RECORDING)throw new IOException("录音未启动，请检查麦克风权限");
            wakeLock=((PowerManager)getSystemService(POWER_SERVICE)).newWakeLock(PowerManager.PARTIAL_WAKE_LOCK,"knx:wake-listener");
            wakeLock.acquire();
            state("listening","说完唤醒词后可以紧接着说指令");
            ((NotificationManager)getSystemService(NOTIFICATION_SERVICE)).notify(11,notification("正在监听 USB 麦克风 · 点击返回"));
            short[] pcm=new short[3840];long frames=0;double processing=0;int routeWait=0;
            WakeClip clip=new WakeClip();
            while(keepRunning){
                int n=recorder.read(pcm,0,pcm.length,AudioRecord.READ_BLOCKING);
                if(!keepRunning)break;
                if(n<=0)throw new IOException("麦克风读取失败（"+n+"），请检查 USB 连接");
                AudioDeviceInfo routed=recorder.getRoutedDevice();
                if(routed!=null && !usb(routed))throw new IOException("录音未路由到 USB 麦克风，请重新连接后重试");
                if(routed==null && ++routeWait>10)throw new IOException("无法确认 USB 录音路由");
                long started=System.nanoTime();double squares=0,maximum=0;
                for(int i=0;i<n;i++){double v=pcm[i]/32768.0;squares+=v*v;maximum=Math.max(maximum,Math.abs(v));}
                double rms=Math.sqrt(squares/n);
                String words=null;
                if(clip.active()){
                    if(clip.append(pcm,n)){
                        File saved=clip.save(new File(getFilesDir(),"recordings"));
                        synchronized(lock){event(new Event(saved.getName(),System.currentTimeMillis(),"recording",-1,-1,0,0,0,null));}
                        NativeKws.reset(engine);
                        state("listening","录音已保存，可点右侧记录回听");
                    }
                }else{
                    clip.remember(pcm,n);
                    if(armRequested){
                        armRequested=false;
                        clip.start(0);
                        state("command_speech","正在录音，5 秒后自动保存");
                    }else words=NativeKws.accept(engine,pcm,n);
                }
                processing+=(System.nanoTime()-started)/1e9;frames+=n;
                synchronized(lock){
                    rmsDb=rms>1e-6 ? 20*Math.log10(rms):-120;peak=maximum;elapsed=frames/48000.0;ratio=processing/elapsed;
                    if(routed!=null){routedName=routed.getProductName().toString();routeConfirmed=true;}
                    if(words!=null)for(String detection:words.split("\n")){
                        String[] parts=detection.split("\t",2); String word=parts[0];
                        if(word.isEmpty())continue;
                        long timestamp=System.currentTimeMillis();
                        if("小诺小诺".equals(word))xiaoCount++;else if("康伴康伴".equals(word))kangCount++;
                        lastWake=timestamp;lastKeyword=word;event(new Event(word,timestamp));
                        clip.start(Integer.parseInt(parts[1]));phase="command_speech";detail="正在录音，5 秒后自动保存";
                    }
                }
            }
        }catch(Throwable error){
            if(keepRunning){failed=true;state("error",error.getMessage()==null ? error.getClass().getSimpleName():error.getMessage());android.util.Log.e("KNX-KWS","Capture failed",error);}
        }finally{
            keepRunning=false;audio=null;
            if(recorder!=null){try{recorder.stop();}catch(Exception ignored){} recorder.release();}
            if(engine!=0)NativeKws.destroy(engine);
            if(wakeLock!=null && wakeLock.isHeld())wakeLock.release();wakeLock=null;
            synchronized(lock){worker=null;rmsDb=-120;peak=0;routeConfirmed=false;if(!failed){phase="stopped";detail="监听已停止，点击开始继续测试";}}
            writeStatus();handler.post(()->{stopForeground(true);stopSelf();});
        }
    }
    private synchronized void writeStatus(){
        try{
            Snapshot s=snapshot();JSONObject j=new JSONObject();
            j.put("phase",s.phase);j.put("detail",s.detail);j.put("running",s.recording);j.put("working",s.working);
            j.put("usb_present",s.usbPresent);j.put("usb_route_confirmed",s.routeConfirmed);j.put("input",s.inputName);j.put("routed_input",s.routedName);
            j.put("capture_hz",48000);j.put("model_hz",16000);j.put("model","stage_12db");j.put("provider","cpu");j.put("threshold",0.25);
            j.put("rms_dbfs",s.rmsDb);j.put("peak",s.peak);j.put("processing_rtf",s.ratio);j.put("audio_seconds",s.elapsed);
            j.put("小诺小诺",s.xiao);j.put("康伴康伴",s.kang);j.put("raw_audio_saved",true);
            JSONArray history=new JSONArray();for(Event event:s.events){JSONObject item=new JSONObject();item.put("keyword",event.word);item.put("time_ms",event.time);
                item.put("kind",event.kind);item.put("class_id",event.classId);item.put("expected_class",event.expectedId);item.put("confidence",event.confidence);
                item.put("inference_ms",event.millis);item.put("audio_seconds",event.seconds);if(event.probabilities!=null){JSONArray p=new JSONArray();for(float v:event.probabilities)p.put(v);item.put("probabilities",p);}history.put(item);}j.put("events",history);
            AtomicFile file=new AtomicFile(new File(getFilesDir(),"kws-status.json"));
            FileOutputStream output=file.startWrite();try{output.write(j.toString(2).getBytes("UTF-8"));file.finishWrite(output);}catch(Exception ex){file.failWrite(output);}
        }catch(Exception ignored){}
    }
    private void restoreHistory(){
        File file=new File(getFilesDir(),"kws-status.json");if(!file.isFile())return;
        try(FileInputStream input=new FileInputStream(file);ByteArrayOutputStream output=new ByteArrayOutputStream()){
            byte[] buffer=new byte[8192];int count;while((count=input.read(buffer))!=-1)output.write(buffer,0,count);
            JSONObject saved=new JSONObject(output.toString("UTF-8"));
            xiaoCount=saved.optInt("小诺小诺");kangCount=saved.optInt("康伴康伴");
            JSONArray counts=saved.optJSONArray("command_counts");if(counts!=null)for(int i=0;i<Math.min(7,counts.length());i++)commandCounts[i]=counts.optInt(i);
            timeouts=saved.optInt("command_timeouts");trials=saved.optInt("labeled_trials");correct=saved.optInt("labeled_correct");
            commandResult=saved.optString("command_result","等待功能指令");commandConfidence=saved.optDouble("command_confidence",0);commandMillis=saved.optDouble("command_inference_ms",0);
            JSONArray history=saved.optJSONArray("events");
            if(history!=null)for(int i=0;i<Math.min(history.length(),80);i++){
                JSONObject item=history.getJSONObject(i);JSONArray p=item.optJSONArray("probabilities");float[] probs=p==null?null:new float[7];
                if(p!=null)for(int k=0;k<Math.min(7,p.length());k++)probs[k]=(float)p.optDouble(k);
                events.add(new Event(item.getString("keyword"),item.getLong("time_ms"),item.optString("kind","wake"),item.optInt("class_id",-1),item.optInt("expected_class",-1),item.optDouble("confidence",0),item.optDouble("inference_ms",0),item.optDouble("audio_seconds",0),probs));
            }
            for(Event e:events)if("wake".equals(e.kind)){lastKeyword=e.word;lastWake=e.time;break;}
            revision++;
        }catch(Exception ignored){}
    }
    @Override public void onDestroy(){requestStop();handler.removeCallbacks(dumpState);super.onDestroy();}
}
