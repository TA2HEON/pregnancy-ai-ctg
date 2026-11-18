import fs from 'node:fs/promises';
import crypto from 'node:crypto';
import {pathToFileURL} from 'node:url';
const skill='C:/Users/user/.codex/plugins/cache/openai-primary-runtime/presentations/26.1017.11052/skills/presentations';
const root='C:/Users/user/Documents/ChatGPT/임산부 AI/presentations/CTG_20261019';
const ref='C:/Users/user/Desktop/2026.10.19.pptx';
const {finalizePresentation}=await import(pathToFileURL(skill+'/container_tools/artifact_tool_utils.mjs').href);
await fs.mkdir(root+'/output',{recursive:true});
const result=await finalizePresentation({
 workspaceDir:root,candidatePath:root+'/build_visual/candidate.pptx',finalPath:root+'/output/CTG_연구진행보고_그림보강_20261019.pptx',
 pythonExecutable:'C:/Users/user/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/python.exe',
 integrityValidatorPath:skill+'/container_tools/inspect_presentation_package_integrity.py',
 layoutValidatorPath:skill+'/container_tools/inspect_presentation_layout_geometry.py',
 layoutArgs:['--expected-slide-size-emu','18288000,10287000','--validate-bullet-geometry','--validate-heading-fit',...[4,9,10,11,13,14].flatMap(n=>['--require-native-table-slide',String(n)])],
 explicitTotalSlideCount:15,
 requiredNativeTableOwnerSlides:[4,9,10,11,13,14],
 requiredNativeChartOwnerSlides:[2,5,6,9,10,11],
 materializeLiteralChartWorkbooks:true,
 fontPolicy:{basis:'reference',families:['Gmarket Sans Bold','Gmarket Sans Medium','Anek Bangla Expanded Medium','Anek Bangla Expanded Bold'],referencePath:ref,referenceSha256:crypto.createHash('sha256').update(await fs.readFile(ref)).digest('hex')},
 verifyArtifactToolImport:true,
 receiptPath:root+'/build_visual/validation.json'
});
console.log(JSON.stringify(result,null,2));
