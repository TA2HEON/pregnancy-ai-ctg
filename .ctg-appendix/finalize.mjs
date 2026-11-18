import fs from 'node:fs/promises';
import {constants} from 'node:fs';
import {pathToFileURL} from 'node:url';
const runtime='C:/Program Files/WindowsApps/OpenAI.CodexPrimaryRuntime.v26-1110-778-0_26.1110.778.0_x64__3k8sg7r9htsxt/dependencies';
process.env.RUNTIME_NODE_MODULES=runtime+'/node/node_modules';
const skill='C:/Users/user/.codex/plugins/cache/openai-primary-runtime/presentations/26.1110.11258/skills/presentations';
const base='C:/Users/user/Documents/ChatGPT/임산부 AI';
const final=base+'/.ctg-appendix/validated/appendix.pptx';
await fs.mkdir(base+'/.ctg-appendix/validated',{recursive:true});
// Windows sandbox does not support hard links. Preserve no-overwrite semantics.
const nativeLink=fs.link;
fs.link=async function(src,dest){try{return await nativeLink(src,dest);}catch(e){if(e.code!=='EPERM'||String(dest).replaceAll('\\','/')!==final)throw e;return await fs.copyFile(src,dest,constants.COPYFILE_EXCL);}};
const {finalizePresentation}=await import(pathToFileURL(skill+'/container_tools/artifact_tool_utils.mjs').href);
const owners=[1,2,3,4,5,6];
const r=await finalizePresentation({workspaceDir:base,candidatePath:base+'/.ctg-appendix/appendix.pptx',finalPath:final,pythonExecutable:runtime+'/python/python.exe',integrityValidatorPath:skill+'/container_tools/inspect_presentation_package_integrity.py',layoutValidatorPath:skill+'/container_tools/inspect_presentation_layout_geometry.py',layoutArgs:['--expected-slide-size-emu','18288000,10287000','--cover-role','none','--validate-heading-fit',...owners.flatMap(n=>['--require-native-table-slide',String(n)])],explicitTotalSlideCount:6,requiredNativeTableOwnerSlides:owners,fontPolicy:{basis:'reference',families:['Gmarket Sans Bold','Gmarket Sans Medium'],referencePath:'C:/Users/user/Desktop/CTG 연구진행상황/연구진행상황_김태헌)2026.10.19.pptx',referenceSha256:'2dafed8abc49d8b72498d2d9f411d6aa8572bfb815385217bc6e9a67866aff60'},verifyArtifactToolImport:true,receiptPath:base+'/.ctg-appendix/validation.json'});
console.log(JSON.stringify({path:r.finalPath,sha256:r.finalSha256,import:r.firstPartyImport,layout:r.presentationLayout}));
