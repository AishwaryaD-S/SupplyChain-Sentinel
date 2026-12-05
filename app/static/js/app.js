const form = document.getElementById('risk-form');
const result = document.getElementById('prediction-result');
if (form && result) form.addEventListener('submit', async (event) => {
  event.preventDefault(); const button = form.querySelector('button'); button.disabled = true; button.textContent = 'Assessing shipment…';
  try { const payload = Object.fromEntries(new FormData(form).entries()); const response = await fetch('/api/predict',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload)}); const data = await response.json(); if (!response.ok) throw new Error(data.error || 'Prediction failed');
    result.classList.remove('hidden'); result.replaceChildren(); const heading=document.createElement('div'); heading.className='eyebrow'; heading.textContent='MODEL ASSESSMENT'; const strong=document.createElement('strong'); strong.textContent=`${data.risk} RISK · ${(data.probability*100).toFixed(1)}%`; const desc=document.createElement('p'); desc.textContent='Estimated probability of late delivery'; const label=document.createElement('b'); label.textContent='Review signals'; const list=document.createElement('ul'); data.factors.forEach(f=>{const li=document.createElement('li');li.textContent=f;list.appendChild(li)}); const note=document.createElement('small');note.textContent=data.disclaimer;result.append(heading,strong,desc,label,list,note);
  } catch(error){result.classList.remove('hidden');result.textContent=error.message;} finally{button.disabled=false;button.innerHTML='Calculate shipment risk <span>→</span>';}
});
const fileInput=document.getElementById('dataset'); if(fileInput) fileInput.addEventListener('change',()=>{document.getElementById('file-name').textContent=fileInput.files[0]?.name || 'No file selected';});
