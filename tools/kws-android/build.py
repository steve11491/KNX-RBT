"""Build a small Java/JNI APK with the official SDK tools, without Gradle downloads."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import zipfile
import xml.etree.ElementTree as ET

HERE=Path(__file__).resolve().parent
RUNTIME=HERE/'runtime'
ROOT=HERE.parents[1]
BOARD=ROOT/'tools/kws-rk3588'
BUILD=RUNTIME/'build'


def run(*command):
    print('RUN '+Path(str(command[0])).name+' '+str(command[1])[:80] if len(command)>1 else str(command),flush=True)
    subprocess.run([str(v) for v in command],check=True,cwd=HERE)


def tools():
    sdk=RUNTIME/'sdk'; sdk.mkdir(parents=True,exist_ok=True)
    platform=sdk/'android.jar'
    if not platform.exists():
        with zipfile.ZipFile(RUNTIME/'android-platform.zip') as archive:
            name=next(n for n in archive.namelist() if n.endswith('/android.jar'))
            platform.write_bytes(archive.read(name))
    with zipfile.ZipFile(RUNTIME/'android-build-tools.zip') as archive:
        for member in archive.infolist():
            parts=Path(member.filename).parts
            if len(parts)<2 or member.is_dir():continue
            relative=Path(*parts[1:])
            if str(relative) not in ['aapt2','zipalign','lib/d8.jar','lib/apksigner.jar'] and not str(relative).startswith('lib64/'):
                continue
            path=sdk/relative
            if not path.exists():
                path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(archive.read(member))
                if relative.name in ['aapt2','zipalign']:path.chmod(0o755)
    jdk=RUNTIME/'jdk';jdk.mkdir(exist_ok=True)
    java_files=list(jdk.glob('*/bin/javac'))
    if not java_files:
        with tarfile.open(RUNTIME/'jdk17.tar.gz') as archive:
            archive.extractall(jdk,filter='data')
        java_files=list(jdk.glob('*/bin/javac'))
    return sdk,java_files[0].parent


def main():
    sdk,java=tools();BUILD.mkdir(exist_ok=True)
    for directory in ['assets/model','generated','classes','dex','lib']:(BUILD/directory).mkdir(parents=True,exist_ok=True)
    model=ROOT/'tools/kws-training/models/20261209/stage_12db'
    for path in model.iterdir():
        if path.is_file():shutil.copyfile(path,BUILD/'assets/model'/path.name)
    # Remove stale classifier assets left by earlier builds.
    for name in ['commands.onnx','mel_filters.bin','config.json']:
        (BUILD/'assets/commands'/name).unlink(missing_ok=True)
    toolchain=BOARD/'runtime/android-ndk-r27c/toolchains/llvm/prebuilt/linux-x86_64'
    run(toolchain/'bin/clang','--target=aarch64-linux-android24','--sysroot='+str(toolchain/'sysroot'),'-shared','-fPIC','-O2','-std=c11','-Wall','-Wextra',
        '-I'+str(BOARD/'runtime'),HERE/'native_bridge.c',
        '-L'+str(BOARD/'runtime/bundle/lib'),'-lsherpa-onnx-c-api',
        '-Wl,-soname,libknx-kws.so','-Wl,--build-id=sha1','-o',BUILD/'lib/libknx-kws.so')
    run(sdk/'aapt2','compile','--dir',HERE/'app/res','-o',BUILD/'resources.zip')
    # The shared manifest follows AGP 8's namespace convention; aapt2 alone needs these attributes.
    android_ns='http://schemas.android.com/apk/res/android'
    ET.register_namespace('android',android_ns)
    manifest=ET.parse(HERE/'app/AndroidManifest.xml')
    element=manifest.getroot();element.set('package','com.knx.wakeupdemo')
    element.set('{'+android_ns+'}versionCode','20261214');element.set('{'+android_ns+'}versionName','0.3.1')
    ET.SubElement(element,'uses-sdk',{'{'+android_ns+'}minSdkVersion':'24','{'+android_ns+'}targetSdkVersion':'32'})
    element.find('application').set('{'+android_ns+'}debuggable','true')
    element.find('application').set('{'+android_ns+'}extractNativeLibs','true')
    manifest.write(BUILD/'AndroidManifest.xml',encoding='utf-8',xml_declaration=True)
    run(sdk/'aapt2','link','-o',BUILD/'base.apk','--manifest',BUILD/'AndroidManifest.xml','-I',sdk/'android.jar',
        '--java',BUILD/'generated','-A',BUILD/'assets',BUILD/'resources.zip')
    sources=sorted((HERE/'app/java').rglob('*.java'))+sorted((BUILD/'generated').rglob('*.java'))
    run(java/'javac','-J-Xmx512m','-encoding','UTF-8','--release','8','-classpath',sdk/'android.jar','-d',BUILD/'classes',*sources)
    run(java/'java','-Xmx768m','-cp',sdk/'lib/d8.jar','com.android.tools.r8.D8','--min-api','24','--lib',sdk/'android.jar','--output',BUILD/'dex',*sorted((BUILD/'classes').rglob('*.class')))
    with zipfile.ZipFile(BUILD/'base.apk','a',compression=zipfile.ZIP_DEFLATED,compresslevel=3) as archive:
        for path in (BUILD/'dex').glob('*.dex'):archive.write(path,path.name)
        archive.write(BUILD/'lib/libknx-kws.so','lib/arm64-v8a/libknx-kws.so')
        for path in (BOARD/'runtime/bundle/lib').glob('*.so'):archive.write(path,'lib/arm64-v8a/'+path.name)
    run(sdk/'zipalign','-f','4',BUILD/'base.apk',BUILD/'aligned.apk')
    key=RUNTIME/'debug.keystore'
    if not key.exists():
        run(java/'keytool','-genkeypair','-keystore',key,'-storepass','android','-keypass','android','-alias','androiddebugkey',
            '-dname','CN=KNX Wakeup Demo,O=KNX,C=CN','-keyalg','RSA','-keysize','2048','-validity','10000')
    apk=RUNTIME/'knx-wakeup-demo-debug.apk'
    run(java/'java','-jar',sdk/'lib/apksigner.jar','sign','--ks',key,'--ks-pass','pass:android','--key-pass','pass:android','--out',apk,BUILD/'aligned.apk')
    run(java/'java','-jar',sdk/'lib/apksigner.jar','verify','--verbose',apk)
    digest=hashlib.sha256(apk.read_bytes()).hexdigest()
    (RUNTIME/(apk.name+'.sha256')).write_text(digest+'  '+apk.name+'\n',encoding='utf-8')
    print(json.dumps({'apk':str(apk),'bytes':apk.stat().st_size,'sha256':digest},ensure_ascii=False),flush=True)


if __name__=='__main__':main()
