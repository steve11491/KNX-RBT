"""Fetch verified Android SDK/JDK components to the project drive."""
import hashlib
import json
from pathlib import Path
import urllib.request
import xml.etree.ElementTree as ET

HERE=Path(__file__).resolve().parent
RUNTIME=HERE/'runtime'


def fetch(url,path,algorithm=None,expected=None):
    if path.exists() and expected and hashlib.new(algorithm,path.read_bytes()).hexdigest()==expected:
        return
    temporary=path.with_suffix(path.suffix+'.part')
    with urllib.request.urlopen(url,timeout=60) as response,temporary.open('wb') as output:
        while chunk:=response.read(1024*1024):output.write(chunk)
    if expected and hashlib.new(algorithm,temporary.read_bytes()).hexdigest()!=expected:
        raise RuntimeError('Publisher checksum mismatch: '+path.name)
    temporary.replace(path)


def main():
    RUNTIME.mkdir(parents=True,exist_ok=True)
    source='https://dl.google.com/android/repository/repository2-1.xml'
    with urllib.request.urlopen(source,timeout=30) as response:tree=ET.fromstring(response.read())
    records=[]
    for package_name,filename in [('platforms;android-34','android-platform.zip'),('build-tools;34.0.0','android-build-tools.zip')]:
        package=next(x for x in tree.iter('remotePackage') if x.attrib.get('path')==package_name)
        archive=next(a for a in package.find('archives').findall('archive') if a.findtext('host-os') in [None,'linux'])
        complete=archive.find('complete')
        url='https://dl.google.com/android/repository/'+complete.findtext('url')
        checksum=complete.findtext('checksum')
        fetch(url,RUNTIME/filename,'sha1',checksum)
        records.append({'package':package_name,'url':url,'sha1':checksum,'size':(RUNTIME/filename).stat().st_size})
        print(json.dumps(records[-1]),flush=True)
    jdk='https://corretto.aws/downloads/latest/amazon-corretto-17-x64-linux-jdk.tar.gz'
    with urllib.request.urlopen('https://corretto.aws/downloads/latest_sha256/amazon-corretto-17-x64-linux-jdk.tar.gz',timeout=30) as response:
        checksum=response.read().decode().split()[0]
    fetch(jdk,RUNTIME/'jdk17.tar.gz','sha256',checksum)
    records.append({'package':'Corretto17-linux-x64','url':jdk,'sha256':checksum,'size':(RUNTIME/'jdk17.tar.gz').stat().st_size})
    (RUNTIME/'tool-sources.json').write_text(json.dumps(records,indent=2),encoding='utf-8')
    print(json.dumps(records[-1]),flush=True)


if __name__=='__main__':main()
