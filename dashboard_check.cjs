const fs=require('fs'), vm=require('vm'), assert=require('assert')
const nodes={}, document={getElementById:id=>nodes[id]??={value:id==='sample'?'-1':'0'}}
vm.runInNewContext(fs.readFileSync('dashboard.html','utf8').split('<script>')[1].split('</script>')[0],{document})
for(const k of ['-1','0','1']) for(const m of ['0','1','2']){
 nodes.sample.value=k
 nodes.order.value=m
 nodes.sample.onchange()
 assert.equal(nodes.bars.innerHTML.match(/<article>/g).length,3)
 assert.equal(nodes.table.innerHTML.match(/<tr>/g).length,4)
 assert(!/undefined|NaN|Infinity/.test(JSON.stringify(nodes)))
 console.log(k,m,nodes.metrics.innerHTML.replace(/<[^>]*>/g,' '))
}
for (const i of ['0','1']) for(const p of ['all','F','B']) for(const k of ['cost','gain','lost']){
 nodes.batch.value=i;nodes.phase.value=p;nodes.sort.value=k;nodes.sort.onchange()
 assert(nodes.groups.innerHTML.includes('<details>'))
 assert(!/undefined|NaN|Infinity/.test(nodes.groups.innerHTML+nodes.overview.textContent))
}
