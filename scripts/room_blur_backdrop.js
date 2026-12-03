/* Presentation only: a screen-space color layer under real geometry. */
function fillPreviewBackdrop(rgba, width, height, fallbackRGB) {
  if (rgba.length !== width * height * 4) throw new Error("Bad image size");
  const stride = width + 1;
  const sat = new Float64Array(stride * (height + 1) * 4);
  let occupied = 0;
  for (let y = 0; y < height; y++) {
    let sw=0,sr=0,sg=0,sb=0;
    for (let x = 0; x < width; x++) {
      const i = (y*width+x)*4, wi=(y*stride+x+1)*4, wo=wi+stride*4;
      const weight=rgba[i+3]/255;
      occupied+=weight>0 ? 1 : 0;
      sw+=weight;sr+=rgba[i]*weight;sg+=rgba[i+1]*weight;sb+=rgba[i+2]*weight;
      sat[wo]=sat[wi]+sw;sat[wo+1]=sat[wi+1]+sr;
      sat[wo+2]=sat[wi+2]+sg;sat[wo+3]=sat[wi+3]+sb;
    }
  }
  const out = new Uint8ClampedArray(width*height*4);
  const global = sat.length-4;
  const prior = sat[global] ? [sat[global+1],sat[global+2],sat[global+3]].map(x=>x/sat[global]) : fallbackRGB;
  function box(x,y,r) {
    const x0=Math.max(0,x-r),y0=Math.max(0,y-r);
    const x1=Math.min(width,x+r+1),y1=Math.min(height,y+r+1);
    const a=(y0*stride+x0)*4,b=(y0*stride+x1)*4,c=(y1*stride+x0)*4,d=(y1*stride+x1)*4;
    const sum=(k)=>sat[d+k]-sat[b+k]-sat[c+k]+sat[a+k];
    const weight=sum(0);
    return weight>=.75?[sum(1)/weight,sum(2)/weight,sum(3)/weight]:null;
  }
  for (let y=0;y<height;y++) for(let x=0;x<width;x++) {
    // Closer supported color wins. Broader scales soften discontinuities;
    // the global mean is used only when little or no local scene is visible.
    const close=box(x,y,3), medium=box(x,y,10), far=box(x,y,25);
    const lo=close??medium??far??prior, hi=medium??far??prior;
    const i=(y*width+x)*4;
    out[i]=.78*lo[0]+.22*hi[0];out[i+1]=.78*lo[1]+.22*hi[1];
    out[i+2]=.78*lo[2]+.22*hi[2];out[i+3]=255;
  }
  return {rgba:out,supportedCells:occupied,blurCells:width*height-occupied};
}
if(typeof module!=="undefined") module.exports={fillPreviewBackdrop};
