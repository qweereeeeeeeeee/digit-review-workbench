/* Manual annotations stay on this browser. No inference or network calls. */
(() => {
  'use strict';
  document.querySelectorAll('.scene').forEach(scene => {
    const focus = scene.boxFocus;
    if (!focus || scene.dataset.manualReady) return;
    scene.dataset.manualReady = 'true';
    const {image, panel} = focus;
    const scope = scene.dataset.annotationScope || image.getAttribute('src');
    const storageKey = `desklens.manual.v1:${scene.dataset.imageSha256 || image.src}:${scope}`;
    let items = [], history = [], drawing = false, drag = null, draft = null;
    const controls = document.createElement('div'); controls.className = 'manual-toolbar';
    function button(text) { const b=document.createElement('button');b.type='button';b.textContent=text;return b; }
    const draw = button('手动框选'); draw.setAttribute('aria-pressed','false');
    const remove = button('删除所选人工框'); remove.disabled=true;
    const undo = button('撤销'); undo.disabled=true;
    const download = button('导出人工标注 JSON');
    controls.append(draw, remove, undo, download);
    const info = document.createElement('p'); info.className='manual-info';info.setAttribute('aria-live','polite');
    const editor = document.createElement('form'); editor.className='manual-editor';editor.hidden=true;
    const nameLabel=document.createElement('label');nameLabel.append('物品名称（可选） ');
    const name=document.createElement('input');name.type='text';name.maxLength=200;name.placeholder='例如：梳子、纸巾';name.setAttribute('aria-label','人工框物品名称');nameLabel.append(name);
    const save=button('保存人工框');save.type='submit';const cancel=button('取消框选');
    editor.append(nameLabel,save,cancel);
    const preview=document.createElement('div');preview.className='manual-draft';preview.hidden=true;scene.append(preview);
    focus.toolbar.after(controls,info,editor);
    function valid(item) {
      const b=item && item.bbox_xyxy_norm;
      return item && typeof item.instance_id==='string' && item.instance_id.startsWith('manual-') &&
        typeof item.label==='string' && item.label.length<=200 && Array.isArray(b) && b.length===4 &&
        b.every(v=>typeof v==='number' && Number.isFinite(v) && v>=0 && v<=1) && b[0]<b[2] && b[1]<b[3];
    }
    function persist() {
      try { localStorage.setItem(storageKey, JSON.stringify(items)); info.textContent=`已在此浏览器保存 ${items.length} 个人工框；不修改模型结果。请导出 JSON 留存。`; }
      catch (_) { info.textContent='浏览器存储不可用：当前框仅在本页保留，请导出 JSON，刷新可能丢失。'; }
    }
    function sync() { focus.setManual(items);undo.disabled=!history.length;download.disabled=!items.length; }
    function checkpoint() { history.push(JSON.stringify(items));if(history.length>50)history.shift(); }
    function setMode(enabled) {
      drawing=enabled;scene.classList.toggle('manual-drawing',enabled);draw.setAttribute('aria-pressed',String(enabled));
      draw.textContent=enabled?'退出框选':'手动框选';
      if(enabled) { focus.hideAll();info.textContent='在照片上按住并拖拽画框；松开后填写名称并保存，Esc 可取消。'; }
    }
    function cancelDraft() {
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
      if(!drawing || event.button!==0 || !event.isPrimary || !image.naturalWidth || drag)return;
      if(draft) {info.textContent='请先保存或取消当前框。';return;}
      event.preventDefault();drag={start:point(event),pointerId:event.pointerId};scene.setPointerCapture(event.pointerId);
      preview.hidden=false;paint(rectangle(drag.start,drag.start));
    });
    scene.addEventListener('pointermove',event=>{
      if(!drag || event.pointerId!==drag.pointerId)return;
      paint(rectangle(drag.start,point(event)));event.preventDefault();
    });
    scene.addEventListener('pointerup',event=>{
      if(!drag || event.pointerId!==drag.pointerId)return;
      const box=rectangle(drag.start,point(event));drag=null;
      if(scene.hasPointerCapture(event.pointerId))scene.releasePointerCapture(event.pointerId);
      const r=image.getBoundingClientRect();
      if((box[2]-box[0])*r.width<6 || (box[3]-box[1])*r.height<6) {
        preview.hidden=true;info.textContent='框太小，未保存；请拖拽至少 6 × 6 屏幕像素。';return;
      }
      draft=box;paint(box);editor.hidden=false;name.value='';name.focus();
      info.textContent='框选完成，请填写名称并保存；这是人工标注，不是模型识别。';
    });
    scene.addEventListener('pointercancel',cancelDraft);
    scene.addEventListener('lostpointercapture',()=>{if(drag)cancelDraft();});
    editor.addEventListener('submit',event=>{
      event.preventDefault();if(!draft)return;
      if(items.length>=200){info.textContent='每个面板最多保存 200 个人工框。';return;}
      checkpoint();
      const suffix=typeof crypto.randomUUID==='function'?crypto.randomUUID():`${Date.now()}-${Math.random().toString(16).slice(2)}`;
      const item={instance_id:`manual-${suffix}`,label:name.value.trim()||'未命名物品',bbox_xyxy_norm:draft,
        source:'manual',created_at:new Date().toISOString(),ground_truth_verified:false};
      items.push(item);cancelDraft();sync();focus.select(item.instance_id);persist();
    });
    cancel.addEventListener('click',cancelDraft);
    scene.addEventListener('boxfocuschange',event=>{remove.disabled=!(event.detail.selected && event.detail.selected.manual);});
    remove.addEventListener('click',()=>{
      const selected=focus.selected();if(!selected || !selected.manual)return;
      checkpoint();items=items.filter(item=>item.instance_id!==selected.id);sync();persist();
    });
    undo.addEventListener('click',()=>{if(!history.length)return;cancelDraft();items=JSON.parse(history.pop());sync();persist();});
    panel.addEventListener('keydown',event=>{if(event.key==='Escape' && drawing){cancelDraft();event.preventDefault();}});
    download.addEventListener('click',()=>{
      const payload={schema_version:'desklens.manual.v1',source:'manual',image_sha256:scene.dataset.imageSha256||null,
        annotation_scope:scope,image_ref:image.getAttribute('src'),image_size:{width:image.naturalWidth,height:image.naturalHeight},
        coordinate_system:'normalized_xyxy_top_left',exported_at:new Date().toISOString(),instances:items};
      const url=URL.createObjectURL(new Blob([JSON.stringify(payload,null,2)],{type:'application/json'}));
      const anchor=document.createElement('a');anchor.href=url;anchor.download='desklens-manual-annotations.json';anchor.click();
      setTimeout(()=>URL.revokeObjectURL(url),1000);
    });
    try {
      const stored=JSON.parse(localStorage.getItem(storageKey)||'[]');
      if(Array.isArray(stored)) {const ids=new Set();items=stored.filter(item=>{if(!valid(item)||ids.has(item.instance_id))return false;ids.add(item.instance_id);return true;}).slice(0,200).map(item=>({...item,source:'manual',ground_truth_verified:false}));}
      info.textContent=`人工框仅保存在此浏览器；已恢复 ${items.length} 个。导出 JSON 可留存，模型结果不会改变。`;
    } catch(_) {info.textContent='浏览器存储不可用或标注数据损坏；可新建框并导出 JSON。';}
    sync();
  });
})();
