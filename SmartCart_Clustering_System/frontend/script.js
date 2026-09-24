const $ = id => document.getElementById(id);
const money = v => '₹' + Number(v).toLocaleString('en-IN', {maximumFractionDigits:0});

async function loadStats(){
  const r = await fetch('/api/stats');
  const d = await r.json();
  $('totalCustomers').textContent = d.rows.toLocaleString();
  $('clusterCount').textContent = d.clusters;
  $('pcaVariance').textContent = (d.explained_variance_ratio.reduce((a,b)=>a+b,0)*100).toFixed(1)+'%';
  const rows = d.cluster_summary.map(c => `<tr><td><span class="cluster-dot"></span>Cluster ${c.cluster}</td><td>${c.customers.toLocaleString()}</td><td>${c.percentage}%</td><td>${money(c.avg_income)}</td><td>${money(c.avg_spending)}</td><td>${c.avg_recency.toFixed(1)} days</td><td>${c.avg_web_visits.toFixed(1)}</td></tr>`).join('');
  $('clusterTable').innerHTML = `<table><thead><tr><th>Cluster</th><th>Customers</th><th>Share</th><th>Avg income</th><th>Avg spending</th><th>Avg recency</th><th>Web visits</th></tr></thead><tbody>${rows}</tbody></table>`;
}

function formData(){
  const data = Object.fromEntries(new FormData($('clusterForm')).entries());
  ['Year_Birth','Income','Kidhome','Teenhome','Recency','MntWines','MntFruits','MntMeatProducts','MntFishProducts','MntSweetProducts','MntGoldProds','NumDealsPurchases','NumWebPurchases','NumCatalogPurchases','NumStorePurchases','NumWebVisitsMonth','Complain','Response'].forEach(k=>data[k]=Number(data[k]));
  return data;
}

$('clusterForm').addEventListener('submit', async e=>{
  e.preventDefault(); $('error').classList.add('hidden');
  try{
    const r = await fetch('/api/cluster',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(formData())});
    const d = await r.json(); if(!r.ok) throw new Error(d.error||'Unable to cluster customer');
    const c=d.cluster_info;
    $('clusterNumber').textContent='Cluster '+d.cluster; $('clusterPill').textContent='Cluster '+d.cluster;
    $('clusterCustomers').textContent=c.customers.toLocaleString(); $('avgIncome').textContent=money(c.avg_income); $('avgSpending').textContent=money(c.avg_spending); $('avgRecency').textContent=c.avg_recency.toFixed(1)+' days';
    $('profileTags').innerHTML=c.profile_tags.map(x=>`<span>${x}</span>`).join(''); $('result').classList.remove('hidden'); $('result').scrollIntoView({behavior:'smooth',block:'start'});
  }catch(err){$('error').textContent=err.message;$('error').classList.remove('hidden')}
});

$('sampleBtn').addEventListener('click',()=>{
  const vals={Year_Birth:1957,Education:'Graduation',Marital_Status:'Single',Income:58138,Kidhome:0,Teenhome:0,Dt_Customer:'04-09-2012',Recency:58,MntWines:635,MntFruits:88,MntMeatProducts:546,MntFishProducts:172,MntSweetProducts:88,MntGoldProds:88,NumDealsPurchases:3,NumWebPurchases:8,NumCatalogPurchases:10,NumStorePurchases:4,NumWebVisitsMonth:7,Complain:0,Response:1};
  for(const [k,v] of Object.entries(vals)){const el=document.querySelector(`[name="${k}"]`); if(el) el.value=v;}
});

loadStats().catch(()=>{$('clusterTable').textContent='Could not load model statistics. Start the Flask backend first.'});
