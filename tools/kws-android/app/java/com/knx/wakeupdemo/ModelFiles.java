package com.knx.wakeupdemo;

import android.content.Context;
import java.io.*;
import java.security.MessageDigest;
import org.json.JSONObject;

final class ModelFiles {
    static File prepareCommands(Context context) throws Exception {
        File directory=new File(context.getFilesDir(),"models/commands_positive_v3");
        if(!directory.isDirectory() && !directory.mkdirs())throw new IOException("无法创建指令模型目录");
        JSONObject metadata=new JSONObject(readAsset(context,"commands/config.json"));
        JSONObject hashes=metadata.getJSONObject("files");
        for(String name:new String[]{"commands.onnx","mel_filters.bin","config.json"}){
            File destination=new File(directory,name);
            if(destination.isFile() && hashes.has(name) && digest(destination).equals(hashes.getString(name)))continue;
            File temporary=new File(directory,name+".part");
            try(InputStream in=context.getAssets().open("commands/"+name);FileOutputStream out=new FileOutputStream(temporary)){
                byte[] buffer=new byte[65536];int n;while((n=in.read(buffer))!=-1)out.write(buffer,0,n);out.getFD().sync();
            }
            if(hashes.has(name) && !digest(temporary).equals(hashes.getString(name)))throw new IOException("指令模型校验失败："+name);
            if(!temporary.renameTo(destination))throw new IOException("指令模型安装失败："+name);
        }
        return directory;
    }
    static File prepare(Context context) throws Exception {
        File directory=new File(context.getFilesDir(),"models/stage_12db");
        if (!directory.isDirectory() && !directory.mkdirs()) throw new IOException("无法创建模型目录");
        JSONObject metadata=new JSONObject(readAsset(context,"model/export-info.json"));
        JSONObject hashes=metadata.getJSONObject("files");
        String[] names={"encoder-trained-chunk-8-left-64.onnx","decoder-trained-chunk-8-left-64.onnx","joiner-trained-chunk-8-left-64.onnx","tokens.txt","keywords_two.txt"};
        byte[] buffer=new byte[65536];
        for (String name:names) {
            File destination=new File(directory,name);
            if (destination.isFile() && (!hashes.has(name) || digest(destination).equals(hashes.getString(name)))) continue;
            File temporary=new File(directory,name+".part");
            try (InputStream input=context.getAssets().open("model/"+name); FileOutputStream output=new FileOutputStream(temporary)) {
                int count; while ((count=input.read(buffer))!=-1) output.write(buffer,0,count);
                output.getFD().sync();
            }
            if (hashes.has(name) && !digest(temporary).equals(hashes.getString(name))) throw new IOException("模型校验失败："+name);
            if (!temporary.renameTo(destination)) throw new IOException("模型安装失败："+name);
        }
        return directory;
    }
    private static String readAsset(Context context,String name) throws IOException {
        try (InputStream in=context.getAssets().open(name); ByteArrayOutputStream out=new ByteArrayOutputStream()) {
            byte[] buffer=new byte[8192]; int n; while ((n=in.read(buffer))!=-1) out.write(buffer,0,n);
            return out.toString("UTF-8");
        }
    }
    private static String digest(File file) throws Exception {
        MessageDigest digest=MessageDigest.getInstance("SHA-256");
        try (InputStream in=new FileInputStream(file)) {
            byte[] buffer=new byte[65536]; int n; while ((n=in.read(buffer))!=-1) digest.update(buffer,0,n);
        }
        StringBuilder out=new StringBuilder(); for (byte b:digest.digest()) out.append(String.format("%02x",b&255));
        return out.toString();
    }
}
