from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import xml.etree.ElementTree as E
import posixpath as P
import json
import re
from io import BytesIO

src=Path(r'C:\Users\user\Desktop\CTG 연구진행상황\연구진행상황_김태헌)2026.10.19.pptx')
base=Path(__file__).parent
draft=base/'candidate.pptx'
out=base/'candidate-restored.pptx'
R='{http://schemas.openxmlformats.org/package/2006/relationships}'
def resolve(part,target): return target.lstrip('/') if target.startswith('/') else P.normpath(P.join(P.dirname(part),target))
def relpath(part): return P.join(P.dirname(part),'_rels',P.basename(part)+'.rels')
def charts(z):
 p='ppt/slides/slide3.xml'
 rels={r.attrib['Id']:resolve(p,r.attrib['Target']) for r in E.fromstring(z.read(relpath(p))) if r.attrib['Type'].endswith('/chart')}
 return [rels[x.attrib['{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id']] for x in E.fromstring(z.read(p)).iter('{http://schemas.openxmlformats.org/drawingml/2006/chart}chart')]
with ZipFile(src) as a, ZipFile(draft) as b:
 data={n:b.read(n) for n in b.namelist()}
 imported=[]
 def copy_part(sp,dp):
  data[dp]=a.read(sp); imported.append((sp,dp))
  sr=relpath(sp)
  if sr in a.namelist():
   root=E.fromstring(a.read(sr))
   for r in root:
    if r.attrib.get('TargetMode')=='External': continue
    source_dep=resolve(sp,r.attrib['Target'])
    dest_dep=resolve(dp,r.attrib['Target'])
    copy_part(source_dep,dest_dep)
   data[relpath(dp)]=a.read(sr)
 source_charts=charts(a);dest_charts=charts(b)
 assert len(source_charts)==len(dest_charts)==4
 for sp,dp in zip(source_charts,dest_charts):
  copy_part(sp,dp)
  root=E.fromstring(data[relpath(dp)])
  workbook=next(resolve(dp,r.attrib['Target']) for r in root if r.attrib['Type'].endswith('/package'))
  with ZipFile(BytesIO(data[workbook])) as w:
   ss='{http://schemas.openxmlformats.org/spreadsheetml/2006/main}'
   cells={c.attrib['r']:c.find(ss+'v').text for c in E.fromstring(w.read('xl/worksheets/sheet1.xml')).iter(ss+'c') if c.find(ss+'v') is not None}
  chart=data[dp].decode('utf-8')
  def refresh(m):
   block=m.group(0)
   formula=re.search(r'<c:f>(.*?)</c:f>',block).group(1)
   col,start,col2,end=re.search(r'!\$([A-Z]+)\$(\d+):\$([A-Z]+)\$(\d+)',formula).groups()
   assert col==col2
   start,end=int(start),int(end)
   points=''.join(f'<c:pt idx="{row-start}"><c:v>{cells[col+str(row)]}</c:v></c:pt>' for row in range(start,end+1) if col+str(row) in cells)
   cache=f'<c:numCache><c:formatCode>General</c:formatCode><c:ptCount val="{end-start+1}"/>{points}</c:numCache>'
   return re.sub(r'<c:numCache>.*?</c:numCache>',cache,block,flags=re.S)
  data[dp]=re.sub(r'<c:numRef>.*?</c:numRef>',refresh,chart,flags=re.S).encode('utf-8')
 ns='{http://schemas.openxmlformats.org/package/2006/content-types}'
 ct=E.fromstring(data['[Content_Types].xml'])
 original_ct=E.fromstring(a.read('[Content_Types].xml'))
 defaults={x.attrib['Extension'] for x in ct if x.tag==ns+'Default'}
 for x in original_ct:
  if x.tag==ns+'Default' and x.attrib['Extension'] not in defaults:
   ct.append(x); defaults.add(x.attrib['Extension'])
 overrides={x.attrib['PartName'] for x in ct if x.tag==ns+'Override'}
 for sp,dp in imported:
  for x in original_ct:
   if x.tag==ns+'Override' and x.attrib['PartName']=='/'+sp and '/'+dp not in overrides:
    y=E.Element(ns+'Override',dict(x.attrib));y.attrib['PartName']='/'+dp;ct.append(y);overrides.add('/'+dp)
 E.register_namespace('',ns[1:-1])
 data['[Content_Types].xml']=E.tostring(ct,encoding='utf-8',xml_declaration=True)
 with ZipFile(out,'w',ZIP_DEFLATED) as z:
  for name,blob in data.items(): z.writestr(name,blob)
 with ZipFile(out) as z:
  assert all(a.read(sp)==z.read(dp) for sp,dp in imported if sp.endswith('.xlsx'))
 print(json.dumps({'restored_parts':imported,'workbooks_identical_to_source':True,'chart_caches_refreshed_from_source_workbooks':True},ensure_ascii=False))
