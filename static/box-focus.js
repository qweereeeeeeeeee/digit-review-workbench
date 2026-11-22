/* Local-only box inspection. Selecting a candidate never reruns inference. */
(() => {
  'use strict';
  document.querySelectorAll('.scene').forEach(scene => {
    if (scene.dataset.focusReady) return;
    const image = scene.querySelector('img');
    const panel = scene.closest('section');
    if (!image || !panel) return;
    const boxes = Array.from(scene.querySelectorAll('.box')).map((element, index) => {
      const x = parseFloat(element.style.left) / 100;
      const y = parseFloat(element.style.top) / 100;
      const w = parseFloat(element.style.width) / 100;
      const h = parseFloat(element.style.height) / 100;
      return {element, index, id: element.dataset.instanceId, x, y, w, h,
        label: element.textContent.trim()};
    }).filter(box => [box.x, box.y, box.w, box.h].every(Number.isFinite) && box.w > 0 && box.h > 0);
    scene.dataset.focusReady = 'true';
    scene.classList.add('focus-ready');
    scene.tabIndex = 0;
    scene.setAttribute('aria-label', '点击物品只显示对应框；重叠时可选择候选；Esc 恢复全部');
    image.draggable = false;
    const toolbar = document.createElement('div');
    toolbar.className = 'focus-toolbar';
    const all = document.createElement('button');
    all.type = 'button'; all.textContent = '显示全部';
    const none = document.createElement('button');
    none.type = 'button'; none.textContent = '隐藏全部';
    const label = document.createElement('label');
    label.append('选择物品 ');
    const select = document.createElement('select');
    select.setAttribute('aria-label', '选择要单独显示的物品');
    const placeholder = document.createElement('option');
    placeholder.value = ''; placeholder.textContent = '点击照片或在这里选择';
    select.append(placeholder);
    for (const box of boxes) {
      const option = document.createElement('option');
      option.value = String(box.index); option.textContent = box.label;
      select.append(option);
    }
    label.append(select); toolbar.append(all, none, label);
    const help = document.createElement('p'); help.className = 'focus-help';
    help.textContent = '点击照片中的物品，仅显示它的框。重叠时默认选较小框，可切换下方候选。点击空白处或按 Esc 恢复全部。';
    const status = document.createElement('output'); status.className = 'focus-status';
    status.setAttribute('aria-live', 'polite');
    const overlaps = document.createElement('div'); overlaps.className = 'focus-overlaps';
    let hits = [];
    let selectedBox = null;
    const rows = Array.from(panel.querySelectorAll('tbody tr[data-instance-id]'));
    function update(mode, selected = null, message = '') {
      selectedBox = mode === 'one' ? selected : null;
      for (const box of boxes) {
        box.element.classList.toggle('focus-hidden', mode === 'none' || (mode === 'one' && box !== selected));
        box.element.classList.toggle('focus-selected', mode === 'one' && box === selected);
      }
      for (const row of rows) row.classList.toggle('focus-selected-row', mode === 'one' && row.dataset.instanceId === selected.id);
      all.setAttribute('aria-pressed', String(mode === 'all'));
      none.setAttribute('aria-pressed', String(mode === 'none'));
      select.value = mode === 'one' ? String(selected.index) : '';
      status.textContent = message || (mode === 'all' ? `显示全部 ${boxes.length} 个框` :
        mode === 'none' ? '框已隐藏；仍可点击物品进行单独查看' : `只显示：${selected.label}`);
      overlaps.replaceChildren();
      if (mode === 'one' && hits.length > 1) {
        const hint = document.createElement('span'); hint.textContent = `此位置有 ${hits.length} 个重叠候选：`;
        overlaps.append(hint);
        for (const candidate of hits) {
          const button = document.createElement('button'); button.type = 'button';
          button.textContent = candidate.label;
          button.setAttribute('aria-pressed', String(candidate === selected));
          button.addEventListener('click', () => update('one', candidate));
          overlaps.append(button);
        }
      }
      scene.dispatchEvent(new CustomEvent('boxfocuschange', {detail: {selected: selectedBox}}));
    }
    function reset(mode) { hits = []; update(mode); }
    all.addEventListener('click', () => reset('all'));
    none.addEventListener('click', () => reset('none'));
    select.addEventListener('change', () => {
      hits = [];
      const selected = boxes.find(box => String(box.index) === select.value);
      selected ? update('one', selected) : reset('all');
    });
    scene.addEventListener('click', event => {
      if (scene.dataset.suppressFocusClick === 'true') {
        delete scene.dataset.suppressFocusClick;
        return;
      }
      if (scene.classList.contains('manual-drawing')) return;
      const rect = image.getBoundingClientRect();
      if (!rect.width || !rect.height) return;
      const x = (event.clientX - rect.left) / rect.width;
      const y = (event.clientY - rect.top) / rect.height;
      hits = boxes.filter(box => x >= box.x && x <= box.x + box.w && y >= box.y && y <= box.y + box.h)
        .sort((a, b) => a.w * a.h - b.w * b.h || a.index - b.index);
      if (hits.length) update('one', hits[0]);
      else update('all', null, '此处没有识别框，已恢复全部；点击不会补充或修改模型识别结果');
    });
    panel.addEventListener('keydown', event => {
      if (event.key === 'Escape' && !scene.classList.contains('manual-drawing')) { reset('all'); event.preventDefault(); }
    });
    for (const row of rows) {
      const box = boxes.find(candidate => candidate.id === row.dataset.instanceId);
      if (!box) continue;
      const first = row.querySelector('td');
      if (first) {
        const button = document.createElement('button'); button.type = 'button';
        button.className = 'focus-row-button'; button.textContent = first.textContent;
        button.setAttribute('aria-label', `单独查看 ${box.label}`);
        first.replaceChildren(button);
      }
      row.addEventListener('click', event => {
        if (event.target.closest('a')) return;
        hits = []; update('one', box);
      });
    }
    scene.before(help, toolbar); scene.after(status, overlaps);
    scene.boxFocus = {
      panel, image, toolbar,
      selected: () => selectedBox,
      showAll: () => reset('all'),
      hideAll: () => reset('none'),
      select: id => { hits = []; const box = boxes.find(b => b.id === id); if (box) update('one', box); },
      setManual: items => {
        for (let i = boxes.length - 1; i >= 0; i--) {
          if (!boxes[i].manual) continue;
          boxes[i].element.remove();
          const option = Array.from(select.options).find(o => o.value === String(boxes[i].index));
          if (option) option.remove();
          boxes.splice(i, 1);
        }
        let index = Math.max(-1, ...boxes.map(b => b.index)) + 1;
        for (const item of items) {
          const [x1,y1,x2,y2] = item.bbox_xyxy_norm;
          const element = document.createElement('div');
          element.className = 'box manual-box'; element.dataset.instanceId = item.instance_id;
          Object.assign(element.style,{left:`${x1*100}%`,top:`${y1*100}%`,width:`${(x2-x1)*100}%`,height:`${(y2-y1)*100}%`});
          const span = document.createElement('span'); span.textContent = `${item.source === 'roi_model' ? '局部识别' : '人工'} · ${item.label}`; element.append(span);
          scene.append(element);
          const box = {element,index:index++,id:item.instance_id,x:x1,y:y1,w:x2-x1,h:y2-y1,label:span.textContent,manual:true};
          boxes.push(box);
          const option = document.createElement('option'); option.value=String(box.index); option.textContent=box.label; select.append(option);
        }
        reset('all');
      }
    };
    update('all');
  });
})();
