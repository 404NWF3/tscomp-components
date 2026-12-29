'use strict';

// Five cross-sections, one per slot. Their counts and the selected filter
// come from the same rows as the list. Depth and ridgelines are illustrative.
class SlotLandscape extends HTMLElement {
  connectedCallback(){
    this.canvas=this.querySelector('canvas');
    this.buttons=[...this.querySelectorAll('button')];
    this.motion=matchMedia('(prefers-reduced-motion: no-preference)');
    this.resize=new ResizeObserver(()=>this.paint());
    this.resize.observe(this.canvas);
    this.counts=[];
    this.hover=-1;
    for(const [i,btn] of this.buttons.entries()){
      btn.onpointerenter=ev=>{if(ev.pointerType!=='touch')this.highlight(i)};
      btn.onpointerleave=()=>this.highlight(-1);
      btn.onfocus=()=>{if(btn.matches(':focus-visible'))this.highlight(i)};
      btn.onblur=()=>this.highlight(-1);
    }
  }
  disconnectedCallback(){
    this.resize.disconnect();
    cancelAnimationFrame(this.frame);
  }
  highlight(index){
    this.hover=index;
    this.paint();
  }
  update(counts,selected){
    this.selected=this.buttons.findIndex(btn=>btn.dataset.peak===selected);
    this.buttons.forEach((btn,i)=>{
      btn.setAttribute('aria-pressed',this.selected===i);
      btn.querySelector('b').textContent=counts[i];
      const name=btn.querySelector('span').textContent;
      btn.title=name+' · '+counts[i]+' 项'+(i===this.selected?'，点击取消筛选':'');
      btn.setAttribute('aria-label',btn.title);
      btn.disabled=!counts[i]&&i!==this.selected;
    });
    if(this.counts.every((v,i)=>counts[i]===v)&&this.counts.length===counts.length){
      this.paint();
      return;
    }
    this.counts=counts;
    const max=Math.max(1,...counts);
    const next=counts.map(n=>n/max);
    const from=this.heights||next.map(h=>h*.75);
    cancelAnimationFrame(this.frame);
    const start=performance.now();
    const animate=now=>{
      const t=this.motion.matches?Math.min(1,Math.max(0,(now-start)/360)):1;
      this.heights=next.map((h,i)=>h+(from[i]-h)*(1-t)**3);
      this.paint();
      if(t<1)this.frame=requestAnimationFrame(animate);
    };
    animate(start);
  }
  paint(){
    if(!this.heights)return;
    const {canvas,heights}=this;
    const w=canvas.clientWidth,h=canvas.clientHeight;
    if(!w||!h)return;
    const dpi=Math.min(devicePixelRatio||1,2);
    if(canvas.width!==Math.round(w*dpi)||canvas.height!==Math.round(h*dpi)){
      canvas.width=Math.round(w*dpi);
      canvas.height=Math.round(h*dpi);
    }
    const ctx=canvas.getContext('2d');
    ctx.setTransform(dpi,0,0,dpi,0,0);
    ctx.clearRect(0,0,w,h);
    const unit=this.clientWidth/heights.length;
    const x0=(w-this.clientWidth)/2+unit/2;
    const focus=this.hover<0?this.selected:this.hover;
    const levels=h<145?34:56;
    const step=Math.max(1,Math.floor(w/410));
    const points=Math.ceil(w/step);
    const tops=heights.map(v=>h*(.747-.62*v));
    const line=new Float32Array(points+1);

    // A projected stack of sections. The ridge shifts with depth and the
    // front traces occlude the ones behind, like a waterfall spectrum.
    const pigments=['#85321f','#ed4819','#ff7539','#ffbc76','#fff1ba','#ff8f45','#ff541c','#f9380d','#822411'];
    const surface=heights.map(()=>h);
    const baseline=Math.max(...heights);
    if(!baseline){
      ctx.strokeStyle='#94989f';
      ctx.setLineDash([2,5]);
      ctx.beginPath();ctx.moveTo(0,h*.72);ctx.lineTo(w,h*.72);ctx.stroke();
      ctx.setLineDash([]);
      return;
    }
    for(let z=0;z<=levels;z++){
      const depth=z/levels;
      const y0=h*(.68+.29*depth);
      const phase=depth*4.7;
      const peaks=heights.map((v,i)=>{
        const dz=depth-[.42,.58,.27,.51,.35][i];
        const skew=dz*(i%2===0?-.84:.66)+.06*Math.sin(dz*8);
        const spread=[.27,.298,.32,.285,.25][i]*(1+.28*Math.sin(phase+i));
        return {
          x:x0+unit*(i+skew),width:unit*spread,
          height:Math.max(0,y0-tops[i])*Math.exp(-dz*dz*(i===2?6.2:8.5))*Math.min(1,10*v)
        };
      });
      for(let j=0;j<=points;j++){
        const x=j*step;
        const u=(x-x0)/unit;
        let rise=0;
        for(const peak of peaks){
          const t=(x-peak.x)/peak.width;
          rise+=peak.height*Math.exp(-.5*t*t);
        }
        const ripples=Math.sin(u*6.8+phase*1.4)+.62*Math.cos(u*12.3-phase*2.7)+.24*Math.sin(u*28+phase*3);
        line[j]=y0-rise*(1+.025*ripples)-h*.018*ripples*baseline;
      }
      for(let i=0;i<heights.length;i++){
        surface[i]=Math.min(surface[i],line[Math.round((x0+unit*i)/step)]);
      }
      ctx.beginPath();
      for(let j=0;j<=points;j++)ctx.lineTo(j*step,line[j]);
      const a=depth*(pigments.length-1);
      const lower=Math.min(pigments.length-2,Math.floor(a));
      const color=mixRGB(pigments[lower],pigments[lower+1],a-lower);
      ctx.lineWidth=h<145 ? .94 : 1.18;
      ctx.strokeStyle=color;
      ctx.stroke();
      ctx.lineTo(w,h);ctx.lineTo(0,h);
      ctx.fillStyle='rgba(34,15,12,.32)';
      ctx.fill();
    }
    // Soft emission from the lines, bounded by the canvas.
    if('filter' in ctx){
      ctx.save();
      ctx.filter='blur(5px)';
      ctx.globalCompositeOperation='screen';
      ctx.globalAlpha=.36;
      ctx.drawImage(canvas,0,0,w,h);
      ctx.restore();
    }
    if(focus>=0){
      const center=(x0+unit*focus)/w;
      const shading=ctx.createLinearGradient(0,0,w,0);
      const size=unit/w;
      for(const [p,a] of [[0,.67],[center-size,.67],[center,0],[center+size,.67],[1,.67]]){
        shading.addColorStop(Math.max(0,Math.min(1,p)),`rgba(15,17,20,${a})`);
      }
      ctx.fillStyle=shading;
      ctx.fillRect(0,0,w,h);
    }
    // Register one control point at each column, also reachable by keyboard.
    surface.forEach((y,i)=>{
      const x=x0+i*unit;
      const hot=focus===i, shown=heights[i]>0;
      ctx.strokeStyle=hot?'#fff3d7':'#ffe3c274';
      ctx.lineWidth=1;
      ctx.setLineDash([2,4]);
      ctx.beginPath();ctx.moveTo(x,y);ctx.lineTo(x,h);ctx.stroke();
      ctx.setLineDash([]);
      if(!shown)return;
      ctx.fillStyle=hot?'#ff632b55':'#ff71362b';
      ctx.beginPath();ctx.arc(x,y,hot?12:8,0,2*Math.PI);ctx.fill();
      ctx.fillStyle=hot?'#fff':'#141517';ctx.strokeStyle='#ffdfb0';ctx.lineWidth=1.8;
      ctx.beginPath();ctx.arc(x,y,hot?5:3,0,2*Math.PI);ctx.fill();ctx.stroke();
    });
  }
}
function mixRGB(a,b,t){
  return 'rgb('+[1,3,5].map(i=>{
    const v=parseInt(a.slice(i,i+2),16);
    return Math.round(v+(parseInt(b.slice(i,i+2),16)-v)*t);
  }).join(',')+')';
}
customElements.define('slot-landscape',SlotLandscape);
