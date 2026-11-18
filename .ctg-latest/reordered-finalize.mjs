import fs from 'node:fs/promises';
import {constants} from 'node:fs';
import {createHash} from 'node:crypto';
import {pathToFileURL} from 'node:url';
const runtime='C:/Program Files/WindowsApps/OpenAI.CodexPrimaryRuntime.v26-1110-778-0_26.1110.778.0_x64__3k8sg7r9htsxt/dependencies';
process.env.RUNTIME_NODE_MODULES=runtime+'/node/node_modules';
const skill='C:/Users/user/.codex/plugins/cache/openai-primary-runtime/presentations/26.1110.11258/skills/presentations';
const base='C:/Users/user/Documents/ChatGPT/임산부 AI';
const source=base+'/output/CTG_clinical_discussion_updated_no_notes.pptx';
const final=base+'/output/CTG_clinical_discussion_ordered_no_notes.pptx';
const nativeLink=fs.link;
fs.link=async(src,dst)=>{try{return await nativeLink(src,dst);}catch(e){if(e.code!=='EPERM'||String(dst).replaceAll('\\','/')!==final)throw e;return fs.copyFile(src,dst,constants.COPYFILE_EXCL);}};
const {finalizePresentation}=await import(pathToFileURL(skill+'/container_tools/artifact_tool_utils.mjs').href);
const tables=[6,12,13,15,16,18,20,21,22,23,24,26],charts=[3,4,8,12,15];
const r=await finalizePresentation({workspaceDir:base,candidatePath:base+'/.ctg-latest/reordered-candidate.pptx',finalPath:final,pythonExecutable:runtime+'/python/python.exe',integrityValidatorPath:skill+'/container_tools/inspect_presentation_package_integrity.py',layoutValidatorPath:skill+'/container_tools/inspect_presentation_layout_geometry.py',layoutArgs:['--expected-slide-size-emu','18288000,10287000','--validate-heading-fit',...tables.flatMap(n=>['--require-native-table-slide',String(n)])],requiredNativeTableOwnerSlides:tables,requiredNativeChartOwnerSlides:charts,materializeLiteralChartWorkbooks:false,nativeChartTargetApplication:'powerpoint',fontPolicy:{basis:'reference',families:['Gmarket Sans Bold','Gmarket Sans Medium'],referencePath:source,referenceSha256:createHash('sha256').update(await fs.readFile(source)).digest('hex')},verifyArtifactToolImport:true,receiptPath:base+'/.ctg-latest/reordered-validation.json'});
console.log(JSON.stringify({path:r.finalPath,sha256:r.finalSha256}));

