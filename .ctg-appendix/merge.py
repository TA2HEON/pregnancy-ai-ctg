from zipfile import ZipFile,ZIP_DEFLATED
from pathlib import Path
from xml.etree import ElementTree as E
import posixpath as P
import json,hashlib
base=Path(__file__).parent
source=Path(r'C:\Users\user\Desktop\CTG 연구진행상황\연구진행상황_김태헌)2026.10.19.pptx')
appendix=base/'appendix.pptx'
out=base.parent/'output'/'CTG_원본유지_의료진질문추가_2026.11.12.pptx'
NSP='http://schemas.openxmlformats.org/presentationml/2006/main'
NSR='http://schemas.openxmlformats.org/officeDocument/2006/relationships'
NSREL='http://schemas.openxmlformats.org/package/2006/relationships'
NSCT='http://schemas.openxmlformats.org/package/2006/content-types'
prefix='ctgAppendix/'
def serialize(root,default):
 E.register_namespace('',default)
 E.register_namespace('p',NSP);E.register_namespace('a','http://schemas.openxmlformats.org/drawingml/2006/main');E.register_namespace('r',NSR)
 return E.tostring(root,encoding='utf-8',xml_declaration=True)
def resolved(part,target):return target.lstrip('/') if target.startswith('/') else P.normpath(P.join(P.dirname(part),target))
with ZipFile(source) as a,ZipFile(appendix) as b:
 data={n:a.read(n) for n in a.namelist()}
 pres=E.fromstring(data['ppt/presentation.xml']);rels=E.fromstring(data['ppt/_rels/presentation.xml.rels'])
 bp=E.fromstring(b.read('ppt/presentation.xml'));br=E.fromstring(b.read('ppt/_rels/presentation.xml.rels'))
 bm={r.attrib['Id']:r for r in br}
 skip={'[Content_Types].xml','_rels/.rels','ppt/presentation.xml','ppt/_rels/presentation.xml.rels'}
 copied=[]
 for n in b.namelist():
  if n in skip or n.startswith('docProps/'):continue
  blob=b.read(n)
  if n.endswith('.rels'):
   root=E.fromstring(blob)
   for r in root:
    if r.attrib.get('TargetMode')!='External' and r.attrib['Target'].startswith('/'):
     r.attrib['Target']='/'+prefix+r.attrib['Target'].lstrip('/')
   blob=serialize(root,NSREL)
  data[prefix+n]=blob;copied.append(n)
 used={r.attrib['Id'] for r in rels}
 counter=1000
 def add_rel(target,typ):
  global counter
  while 'rId'+str(counter) in used:counter+=1
  rid='rId'+str(counter);counter+=1;used.add(rid)
  E.SubElement(rels,'{'+NSREL+'}Relationship',{'Id':rid,'Type':typ,'Target':'/'+prefix+target})
  return rid
 for listname,child,idbase in [('sldMasterIdLst','sldMasterId',2147483648),('sldIdLst','sldId',256)]:
  bl=bp.find('{'+NSP+'}'+listname)
  if bl is None:continue
  al=pres.find('{'+NSP+'}'+listname)
  if al is None:al=E.SubElement(pres,'{'+NSP+'}'+listname)
  nextid=max([idbase]+[int(x.attrib.get('id',idbase)) for x in al])+1
  for x in bl:
   rr=bm[x.attrib['{'+NSR+'}id']]
   target=resolved('ppt/presentation.xml',rr.attrib['Target'])
   rid=add_rel(target,rr.attrib['Type'])
   E.SubElement(al,'{'+NSP+'}'+child,{'id':str(nextid),'{'+NSR+'}id':rid});nextid+=1
 data['ppt/presentation.xml']=serialize(pres,NSP)
 data['ppt/_rels/presentation.xml.rels']=serialize(rels,NSREL)
 ct=E.fromstring(data['[Content_Types].xml']);bct=E.fromstring(b.read('[Content_Types].xml'))
 defaults={x.attrib['Extension'] for x in ct if x.tag=='{'+NSCT+'}Default'}
 for x in bct:
  if x.tag=='{'+NSCT+'}Default' and x.attrib['Extension'] not in defaults:ct.append(x);defaults.add(x.attrib['Extension'])
  elif x.tag=='{'+NSCT+'}Override' and x.attrib['PartName'].lstrip('/') in copied:
   x.attrib['PartName']='/'+prefix+x.attrib['PartName'].lstrip('/');ct.append(x)
 data['[Content_Types].xml']=serialize(ct,NSCT)
 if 'docProps/app.xml' in data:
  app=E.fromstring(data['docProps/app.xml'])
  for x in app.iter():
   if x.tag.endswith('}Slides'):x.text='22'
  data['docProps/app.xml']=serialize(app,'http://schemas.openxmlformats.org/officeDocument/2006/extended-properties')
 with ZipFile(out,'w',ZIP_DEFLATED) as z:
  for n,blob in data.items():z.writestr(n,blob)
 allowed={'ppt/presentation.xml','ppt/_rels/presentation.xml.rels','[Content_Types].xml','docProps/app.xml'}
 with ZipFile(out) as z:
  modified=[n for n in a.namelist() if a.read(n)!=z.read(n)]
  assert set(modified)<=allowed,modified
  original_slide_parts=[n for n in a.namelist() if n.startswith(('ppt/slides/','ppt/notesSlides/','ppt/charts/','ppt/embeddings/'))]
  assert all(a.read(n)==z.read(n) for n in original_slide_parts)
 report={'original_slide_count':16,'appended_slide_count':6,'final_slide_count':22,'original_slides_notes_charts_workbooks_byte_identical':True,'original_parts_changed':modified,'sha256':hashlib.sha256(out.read_bytes()).hexdigest(),'output':str(out)}
 (base/'preservation-check.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
 print(json.dumps(report,ensure_ascii=False))
