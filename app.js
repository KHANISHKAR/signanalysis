const API_BASE = '';

document.addEventListener('DOMContentLoaded', () => {
    loadReferences();
    setupDropzones();
    setupButtons();
});

let selectedRefFile = null;
let selectedDocFile = null;

async function loadReferences() {
    try {
        const res = await fetch(`${API_BASE}/references`);
        if(!res.ok) return;
        const data = await res.json();
        renderReferenceGrid(data.references || []);
    } catch (e) {
        console.error("Failed to load references", e);
    }
}

function renderReferenceGrid(names) {
    const grid = document.getElementById('ref-grid');
    grid.innerHTML = '';
    
    names.forEach(name => {
        const card = document.createElement('div');
        card.className = 'ref-thumb-card';
        
        const img = document.createElement('img');
        img.src = `${API_BASE}/uploads/references/${name}.png?t=${Date.now()}`;
        
        const nameEl = document.createElement('div');
        nameEl.className = 'name';
        nameEl.textContent = name;
        
        const btn = document.createElement('button');
        btn.className = 'btn-delete';
        btn.innerHTML = '&times;';
        btn.onclick = () => deleteReference(name);
        
        card.appendChild(img);
        card.appendChild(nameEl);
        card.appendChild(btn);
        grid.appendChild(card);
    });
}

async function addReference(file, name) {
    if (!file || !name) return alert('Provide file and name');
    
    const spinner = document.getElementById('ref-spinner');
    spinner.classList.remove('hidden');
    
    const formData = new FormData();
    formData.append('file', file);
    formData.append('name', name);
    
    try {
        const res = await fetch(`${API_BASE}/references`, {
            method: 'POST',
            body: formData
        });
        if (!res.ok) throw new Error('Upload failed');
        
        document.getElementById('signer-name').value = '';
        selectedRefFile = null;
        document.getElementById('ref-dropzone').querySelector('p').textContent = 'Drop reference signature image or click to upload';
        
        await loadReferences();
    } catch (e) {
        alert(e.message);
    } finally {
        spinner.classList.add('hidden');
    }
}

async function deleteReference(name) {
    try {
        await fetch(`${API_BASE}/references/${name}`, { method: 'DELETE' });
        await loadReferences();
    } catch (e) {
        alert("Failed to delete reference");
    }
}

async function analyseDocument(file) {
    const spinner = document.getElementById('analyse-spinner');
    const btn = document.getElementById('btn-analyse');
    
    spinner.classList.remove('hidden');
    btn.disabled = true;
    
    const formData = new FormData();
    formData.append('document', file);
    
    try {
        const res = await fetch(`${API_BASE}/analyse`, {
            method: 'POST',
            body: formData
        });
        
        if (!res.ok) {
            let msg = 'Analysis failed';
            try {
                const body = await res.json();
                if(body.detail) msg = typeof body.detail === 'string' ? body.detail : JSON.stringify(body.detail);
            } catch(e){}
            throw new Error(msg);
        }
        
        const data = await res.json();
        renderResults(data);
    } catch (e) {
        alert(e.message);
    } finally {
        spinner.classList.add('hidden');
        btn.disabled = false;
    }
}

function renderResults(data) {
    document.getElementById('section-results').classList.remove('hidden');
    
    const textBlock = document.getElementById('extracted-text-block');
    textBlock.textContent = data.extracted_text || '';
    document.getElementById('char-count').textContent = `${(data.extracted_text || '').length} characters`;
    
    const badge = document.getElementById('verdict-badge');
    badge.className = 'verdict-badge';
    const bar = document.getElementById('confidence-bar');
    bar.className = 'confidence-bar';
    bar.style.width = '0%';
    
    let isForged = data.verdict === 'Forged';
    let isLegit = data.verdict === 'Legit';
    
    badge.textContent = data.verdict;
    
    if (isLegit) {
        badge.classList.add('legit');
        bar.classList.add('legit');
    } else if (isForged) {
        badge.classList.add('forged');
        bar.classList.add('forged');
    } else {
        badge.classList.add('no-ref');
        bar.classList.add('no-ref');
    }
    
    document.getElementById('confidence-score').textContent = `${(data.confidence || 0).toFixed(1)}%`;
    document.getElementById('matched-ref').textContent = data.matched_ref ? `Compared against: ${data.matched_ref}` : '';
    
    setTimeout(() => {
        bar.style.width = `${Math.min(100, Math.max(0, data.confidence || 0))}%`;
    }, 100);
    
    const list = document.getElementById('score-breakdown-list');
    list.innerHTML = '';
    if (data.all_scores && data.all_scores.length > 0) {
        data.all_scores.forEach(s => {
            const row = document.createElement('div');
            row.className = 'score-item';
            row.innerHTML = `<span>${s.name}</span><span>${(s.score * 100).toFixed(1)}%</span>`;
            list.appendChild(row);
        });
    } else {
        list.textContent = 'No scores to breakdown';
    }
}

function setupButtons() {
    document.getElementById('btn-add-ref').addEventListener('click', () => {
        const name = document.getElementById('signer-name').value.trim();
        addReference(selectedRefFile, name);
    });
    
    document.getElementById('btn-analyse').addEventListener('click', () => {
        if (selectedDocFile) analyseDocument(selectedDocFile);
    });
    
    document.getElementById('btn-copy').addEventListener('click', async () => {
        const text = document.getElementById('extracted-text-block').textContent;
        await navigator.clipboard.writeText(text);
        const btn = document.getElementById('btn-copy');
        btn.textContent = 'Copied!';
        setTimeout(() => { btn.textContent = '📋 Copy to clipboard'; }, 2000);
    });
}

function setupDropzones() {
    const refZone = document.getElementById('ref-dropzone');
    const refInput = document.getElementById('ref-input');
    
    refZone.addEventListener('click', () => refInput.click());
    
    refInput.addEventListener('change', (e) => {
        if(e.target.files.length) handleRefFile(e.target.files[0]);
    });
    
    refZone.addEventListener('dragover', e => {
        e.preventDefault();
        refZone.classList.add('drag-over');
    });
    refZone.addEventListener('dragleave', e => {
        refZone.classList.remove('drag-over');
    });
    refZone.addEventListener('drop', e => {
        e.preventDefault();
        refZone.classList.remove('drag-over');
        if(e.dataTransfer.files.length) handleRefFile(e.dataTransfer.files[0]);
    });
    
    function handleRefFile(file) {
        if (file.type !== 'image/jpeg' && file.type !== 'image/png') {
            return alert('Only JPEG/PNG for references');
        }
        selectedRefFile = file;
        refZone.querySelector('p').textContent = `${file.name} (${(file.size/1024).toFixed(1)} KB)`;
    }
    
    const docZone = document.getElementById('doc-dropzone');
    const docInput = document.getElementById('doc-input');
    
    docZone.addEventListener('click', (e) => {
        if (e.target.tagName !== 'IMG') docInput.click();
    });
    
    docInput.addEventListener('change', (e) => {
        if(e.target.files.length) handleDocFile(e.target.files[0]);
    });
    
    docZone.addEventListener('dragover', e => {
        e.preventDefault();
        docZone.classList.add('drag-over');
    });
    docZone.addEventListener('dragleave', e => {
        docZone.classList.remove('drag-over');
    });
    docZone.addEventListener('drop', e => {
        e.preventDefault();
        docZone.classList.remove('drag-over');
        if(e.dataTransfer.files.length) handleDocFile(e.dataTransfer.files[0]);
    });
    
    function handleDocFile(file) {
        selectedDocFile = file;
        const p = document.getElementById('doc-upload-text');
        const img = document.getElementById('doc-preview');
        const btn = document.getElementById('btn-analyse');
        
        p.textContent = `${file.name} (${(file.size/1024).toFixed(1)} KB)`;
        
        if (file.type.startsWith('image/')) {
            const reader = new FileReader();
            reader.onload = e => {
                img.src = e.target.result;
                img.classList.remove('hidden');
            };
            reader.readAsDataURL(file);
        } else {
            img.classList.add('hidden');
        }
        
        btn.disabled = false;
    }
}
