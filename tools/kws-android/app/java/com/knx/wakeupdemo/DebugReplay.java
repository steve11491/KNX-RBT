package com.knx.wakeupdemo;

import android.content.Context;
import android.content.pm.ApplicationInfo;
import java.io.*;
import java.nio.*;
import org.json.*;

/** ADB file regression hook for this debug APK; never enables microphone capture. */
final class DebugReplay {
    static void start(Context context){
        if((context.getApplicationInfo().flags & ApplicationInfo.FLAG_DEBUGGABLE)==0)return;
        Context app=context.getApplicationContext();
        new Thread(()->run(app),"KNX-command-replay").start();
    }
    private static byte[] read(File file) throws IOException {
        if(file.length()>1024*1024)throw new IOException("Oversized replay fixture");
        try(FileInputStream in=new FileInputStream(file);ByteArrayOutputStream out=new ByteArrayOutputStream()){
            byte[] b=new byte[8192];int n;while((n=in.read(b))!=-1)out.write(b,0,n);return out.toByteArray();
        }
    }
    private static void run(Context context){
        JSONObject report=new JSONObject();long engine=0;
        try{
            File directory=new File(context.getFilesDir(),"replay").getCanonicalFile();
            JSONArray fixtures=new JSONArray(new String(read(new File(directory,"replay.json")),"UTF-8"));
            engine=NativeCommands.create(ModelFiles.prepareCommands(context).getAbsolutePath());
            JSONArray results=new JSONArray();int matches=0;double maximum=0,totalMs=0;
            for(int i=0;i<fixtures.length();i++){
                JSONObject item=fixtures.getJSONObject(i);File source=new File(directory,item.getString("file")).getCanonicalFile();
                if(!source.getParentFile().equals(directory))throw new IOException("Replay path outside fixtures");
                byte[] bytes=read(source);if(bytes.length%4!=0)throw new IOException("Invalid float PCM fixture");
                float[] pcm=new float[bytes.length/4];ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer().get(pcm);
                long begin=System.nanoTime();float[] p=NativeCommands.classify(engine,pcm);double ms=(System.nanoTime()-begin)/1e6;
                int winner=0;for(int k=1;k<7;k++)if(p[k]>p[winner])winner=k;
                int cid=p[winner]>=0.3?winner:6;double error=0;JSONArray probabilities=new JSONArray(),reference=item.getJSONArray("probabilities");
                for(int k=0;k<7;k++){probabilities.put(p[k]);error=Math.max(error,Math.abs(p[k]-reference.getDouble(k)));}
                maximum=Math.max(maximum,error);totalMs+=ms;if(cid==item.getInt("expected"))matches++;
                JSONObject row=new JSONObject();row.put("file",item.getString("file"));row.put("class_id",cid);row.put("expected",item.getInt("expected"));
                row.put("label",item.getInt("label"));row.put("probabilities",probabilities);row.put("max_probability_error",error);row.put("inference_ms",ms);results.put(row);
            }
            report.put("completed",true);report.put("fixtures",fixtures.length());report.put("matches_reference",matches);
            report.put("max_probability_error",maximum);report.put("mean_inference_ms",totalMs/fixtures.length());report.put("results",results);
        }catch(Throwable error){try{report.put("completed",false);report.put("error",error.toString());}catch(Exception ignored){}android.util.Log.e("KNX-Replay","Replay failed",error);}
        finally{
            if(engine!=0)NativeCommands.destroy(engine);
            File destination=new File(context.getFilesDir(),"command-replay-result.json"),temporary=new File(context.getFilesDir(),"command-replay-result.json.part");
            try{
                try(FileOutputStream out=new FileOutputStream(temporary)){out.write(report.toString(2).getBytes("UTF-8"));out.getFD().sync();}
                if(!temporary.renameTo(destination))throw new IOException("Replay result rename failed");
            }catch(Exception error){android.util.Log.e("KNX-Replay","Result write failed",error);}
        }
    }
    private DebugReplay(){}
}
