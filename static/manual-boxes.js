/* Pointer-selected ROI triggers real backend inference on pointer release. */
(() => {
  'use strict';
  document.querySelectorAll('.scene').forEach(scene => {
    const focus = scene.boxFocus;
    if (!focus || scene.dataset.manualReady) return;
    scene.dataset.manualReady = 'true';
    const {image, panel} = focus;
    const scope = scene.dataset.annotationScope || image.getAttribute('src');
    const storageKey = `desklens.region.v1:${scene.dataset.imageSha256 || image.src}:${scope}`;
    let items = [], history = [], drawing = false, drag = null, draft = null, busy = false, requestSerial = 0, controller = null;
    const controls = document.createElement('div'); controls.className = 'manual-toolbar';
    function button(text) { const b=document.createElement('button');b.type='button';b.textContent=text;return b; }
    const draw = button('框选并识别'); draw.setAttribute('aria-pressed','false');
    const remove = button('移除所选局部结果'); remove.disabled=true;
    const undo = button('撤销'); undo.disabled=true;
    const download = button('导出局部识别 JSON');
    const backend=document.createElement('select');backend.setAttribute('aria-label','局部识别模型');
    for(const [value,label] of [['local','本地 YOLO + SAM'],['cloud','云端多模态（发送框内裁剪）']]) {
      const option=document.createElement('option');option.value=value;option.textContent=label;backend.append(option);
    }
    const consent=document.createElement('input');consent.type='checkbox';
    const consentLabel=document.createElement('label');consentLabel.append(consent,' 允许本图裁剪发送至已配置 API（核验含框周边扩展裁剪的分割前景）');
    consentLabel.hidden=true;
    backend.addEventListener('change',()=>{consentLabel.hidden=backend.value!=='cloud';consent.checked=false;});
    const verify=document.createElement('input');verify.type='checkbox';verify.checked=true;
    const verifyLabel=document.createElement('label');verifyLabel.append(verify,' 前景分割双视图核验（额外一次云端调用）');
    verifyLabel.hidden=true;
    backend.addEventListener('change',()=>{verifyLabel.hidden=backend.value!=='cloud';});
    controls.append(draw,backend,consentLabel,verifyLabel,remove,undo,download);
    const info = document.createElement('p'); info.className='manual-info';info.setAttribute('aria-live','polite');
    const editor = document.createElement('div'); editor.className='manual-editor';editor.hidden=true;
    const retry=button('重试识别');const cancel=button('取消当前框');
    editor.append(retry,cancel);
    const preview=document.createElement('div');preview.className='manual-draft';preview.hidden=true;scene.append(preview);
    focus.toolbar.after(controls,info,editor);
    function valid(item) {
      const b=item && item.bbox_xyxy_norm;
      return item && typeof item.instance_id==='string' && item.instance_id.startsWith('roi-') &&
        typeof item.label==='string' && item.source==='roi_model' && Array.isArray(b) && b.length===4 &&
        b.every(v=>typeof v==='number' && Number.isFinite(v) && v>=0 && v<=1) && b[0]<b[2] && b[1]<b[3];
    }
    function persist() {
      try { localStorage.setItem(storageKey, JSON.stringify(items)); return true; }
      catch (_) { info.textContent='浏览器存储不可用：当前框仅在本页保留，请导出 JSON，刷新可能丢失。'; }
    }
    function sync() { focus.setManual(items);undo.disabled=busy||!history.length;download.disabled=!items.length; }
    function checkpoint() { history.push(JSON.stringify(items));if(history.length>50)history.shift(); }
    function setMode(enabled) {
      drawing=enabled;scene.classList.toggle('manual-drawing',enabled);draw.setAttribute('aria-pressed',String(enabled));
      draw.textContent=enabled?'退出框选':'框选并识别';
      if(enabled) { focus.hideAll();info.textContent='在照片上拖拽框住一个物品，松开即开始模型识别，无需填写名称。'; }
    }
    function cancelDraft() {
      requestSerial++;if(controller)controller.abort();controller=null;busy=false;
      backend.disabled=false;consent.disabled=false;draw.disabled=false;retry.disabled=false;
      if(drag && scene.hasPointerCapture(drag.pointerId))scene.releasePointerCapture(drag.pointerId);
      drag=null;draft=null;preview.hidden=true;editor.hidden=true;setMode(false);focus.showAll();
    }
    function point(event) {
      const r=image.getBoundingClientRect();
      return [Math.max(0,Math.min(1,(event.clientX-r.left)/r.width)),Math.max(0,Math.min(1,(event.clientY-r.top)/r.height))];
    }
    function rectangle(a,b) {return [Math.min(a[0],b[0]),Math.min(a[1],b[1]),Math.max(a[0],b[0]),Math.max(a[1],b[1])];}
    function paint(box) {Object.assign(preview.style,{left:`${box[0]*100}%`,top:`${box[1]*100}%`,width:`${(box[2]-box[0])*100}%`,height:`${(box[3]-box[1])*100}%`});}
    draw.addEventListener('click',()=>drawing?cancelDraft():setMode(true));
    scene.addEventListener('pointerdown',event=>{
      if(!drawing)delete scene.dataset.suppressFocusClick;
      if(!drawing || event.button!==0 || !event.isPrimary || !image.naturalWidth || drag)return;
      if(draft || busy) {info.textContent='当前框正在识别或等待重试，请先取消后重新框选。';return;}
      event.preventDefault();drag={start:point(event),pointerId:event.pointerId};scene.setPointerCapture(event.pointerId);
      preview.hidden=false;paint(rectangle(drag.start,drag.start));
    });
    scene.addEventListener('pointermove',event=>{
      if(!drag || event.pointerId!==drag.pointerId)return;
      paint(rectangle(drag.start,point(event)));event.preventDefault();
    });
    scene.addEventListener('pointerup',event=>{
      if(!drag || event.pointerId!==drag.pointerId)return;
      scene.dataset.suppressFocusClick='true';
      const box=rectangle(drag.start,point(event));drag=null;
      if(scene.hasPointerCapture(event.pointerId))scene.releasePointerCapture(event.pointerId);
      const r=image.getBoundingClientRect();
      if((box[2]-box[0])*r.width<6 || (box[3]-box[1])*r.height<6) {
        preview.hidden=true;info.textContent='框太小，未保存；请拖拽至少 6 × 6 屏幕像素。';return;
      }
      draft=box;paint(box);editor.hidden=false;recognize();
    });
    scene.addEventListener('pointercancel',cancelDraft);
    scene.addEventListener('lostpointercapture',()=>{if(drag)cancelDraft();});
    async function recognize() {
      if(!draft || busy)return;
      if(items.length>=200){info.textContent='局部结果已达 200 项，请移除部分结果后重试。';return;}
      if(backend.value==='cloud' && !consent.checked) {
        info.textContent='请勾选本图裁剪的云端使用授权后重试，或改用本地模型。';return;
      }
      if(!/^https?:$/.test(location.protocol)) {
        info.textContent='框选识别需要后端服务；请按 README 启动 report_app 并通过服务地址打开本报告。';return;
      }
      busy=true;const serial=++requestSerial;const box=[...draft];
      controller=new AbortController();const signal=controller.signal;
      backend.disabled=true;consent.disabled=true;draw.disabled=true;retry.disabled=true;undo.disabled=true;remove.disabled=true;
      info.textContent=verify.checked && backend.value==='cloud' ? '正在运行紧裁剪、前景分割和双视图核验…' : '模型正在识别框内物品…完成后自动显示名称和边框（可能需要数十秒）。';
      const timer=setTimeout(()=>controller?.abort(),180000);
      try {
        const source=await fetch(image.src,{signal});
        if(!source.ok)throw new Error('IMAGE_LOAD_FAILED');
        const form=new FormData();form.append('file',await source.blob(),'source.jpg');
        form.append('selection',JSON.stringify({bbox:box,backend:backend.value,
          allow_cloud:backend.value==='cloud' && consent.checked,
          verify:backend.value==='cloud' && verify.checked,image_sha256:scene.dataset.imageSha256||null}));
        const response=await fetch('/api/regions',{method:'POST',body:form,signal});
        if(!response.headers.get('content-type')?.includes('application/json'))throw new Error('INFERENCE_SERVICE_UNAVAILABLE');
        const result=await response.json();
        if(serial!==requestSerial)return;
        if(!response.ok || result.status==='failed')throw new Error(result.error?.code||result.error?.reason||'INFERENCE_FAILED');
        if(!Array.isArray(result.instances))throw new Error('INVALID_RESPONSE');
        if(!result.instances.length){info.textContent='模型未识别到可辨认物品。请缩紧主体范围、切换模型或重试；未生成物品名称。';return;}
        const additions=result.instances.map(item=>({...item,recognition:result,
          selection_bbox_xyxy_norm:box,created_at:result.created_at}));
        if(!additions.every(valid))throw new Error('INVALID_RESPONSE');
        if(items.length+additions.length>200)throw new Error('RESULT_LIMIT');
        checkpoint();items.push(...additions);cancelDraft();sync();focus.select(result.selected_instance_id || additions[0].instance_id);
        const selected=additions.find(item=>item.instance_id===result.selected_instance_id)||additions[0];
        const model=result.metadata?.returned_model||result.metadata?.model||result.metadata?.model_path||backend.value;
        const consensus=result.consensus;
        const verified=consensus ? (consensus.status==='consistent' ? '双视图一致：可展示，仍需人工确认。' : `双视图待复核：${(consensus.reason || consensus.candidates?.flatMap(item=>item.reasons).join('、') || '证据不一致')}。`) : '';
        info.textContent=`识别结果：${selected.label}；${result.backend==='cloud'?'模型自报分数':'检测分数'} ${selected.confidence.toFixed(2)}；${result.elapsed_seconds.toFixed(1)} 秒；模型 ${model}。`+
          (result.review_required?'有多个候选、低分或核验争议，请复核；':'')+verified+' 人工选择区域，名称来自模型。';
        persist();
      } catch(error) {
        if(serial!==requestSerial)return;
        info.textContent=error.name==='AbortError'?'等待超时，可重试；服务端任务可能仍在完成。':`识别失败：${error.message}。请确认推理服务已启动，可重试或切换模型。`;
      } finally {
        clearTimeout(timer);
        if(serial===requestSerial){busy=false;controller=null;backend.disabled=false;consent.disabled=false;draw.disabled=false;retry.disabled=false;undo.disabled=!history.length;}
      }
    }
    retry.addEventListener('click',recognize);
    cancel.addEventListener('click',()=>{cancelDraft();info.textContent='已取消当前框；已发送的服务端请求可能仍会完成，结果不会加入本页。';});
    scene.addEventListener('boxfocuschange',event=>{remove.disabled=busy||!(event.detail.selected && event.detail.selected.manual);});
    remove.addEventListener('click',()=>{
      const selected=focus.selected();if(!selected || !selected.manual)return;
      checkpoint();items=items.filter(item=>item.instance_id!==selected.id);sync();persist();
    });
    undo.addEventListener('click',()=>{if(!history.length)return;cancelDraft();items=JSON.parse(history.pop());sync();persist();});
    panel.addEventListener('keydown',event=>{if(event.key==='Escape' && drawing){cancelDraft();event.preventDefault();}});
    download.addEventListener('click',()=>{
      const payload={schema_version:'desklens.region.v1',source:'roi_model',image_sha256:scene.dataset.imageSha256||null,
        annotation_scope:scope,image_ref:image.getAttribute('src'),image_size:{width:image.naturalWidth,height:image.naturalHeight},
        coordinate_system:'normalized_xyxy_top_left',exported_at:new Date().toISOString(),instances:items};
      const url=URL.createObjectURL(new Blob([JSON.stringify(payload,null,2)],{type:'application/json'}));
      const anchor=document.createElement('a');anchor.href=url;anchor.download='desklens-region-predictions.json';anchor.click();
      setTimeout(()=>URL.revokeObjectURL(url),1000);
    });
    try {
      const stored=JSON.parse(localStorage.getItem(storageKey)||'[]');
      if(Array.isArray(stored)) {const ids=new Set();items=stored.filter(item=>{if(!valid(item)||ids.has(item.instance_id))return false;ids.add(item.instance_id);return true;}).slice(0,200).map(item=>({...item,source:'roi_model',ground_truth_verified:false}));}
      info.textContent=`框选后模型立即识别；已恢复 ${items.length} 个局部结果。默认本地推理，云端需勾选本图授权。`;
    } catch(_) {info.textContent='浏览器存储不可用或标注数据损坏；可重新框选识别并导出 JSON。';}
    sync();
  });
})();
