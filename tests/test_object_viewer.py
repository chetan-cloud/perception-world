import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np

from perception.reconstruction.object_viewer import export_viewer


class ObjectViewerTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which("node"),"Node.js is required for canvas renderer checks")
    def test_live_render_keeps_other_pixels_sharp_during_orbit(self):
        js = """
        const {strict:assert}=require("node:assert");
        const {frame,start}=require(process.argv[1]);
        let scene={points:[],ids:[],rgb:[],evidence:{2:{usable_reference:true,geometry_sufficient:true}}};
        for(let x=-28;x<=28;x++) for(let y=-14;y<=14;y++) {
          scene.points.push([x*.014,y*.014,x<0?-.12:.05]);
          scene.ids.push(x<0?1:2);
          scene.rgb.push((x+y)%2?[255,150,20]:[0,20,150]);
        }
        for(const yaw of [0,.45,-.65]) {
          const c={yaw,pitch:.12,zoom:.85};
          const raw=frame(scene,128,96,c,false), blurred=frame(scene,128,96,c);
          assert.deepEqual(blurred.owner,raw.owner);
          let changed=0;
          for(let i=0;i<raw.owner.length;i++) for(let k=0;k<3;k++) {
            if(raw.colors[4*i+k]===blurred.colors[4*i+k]) continue;
            assert.equal(raw.owner[i],1); changed++;
          }
          assert(changed>0);
        }
        const events={}, handlers={}, status={};
        const canvas={width:128,height:96,
          addEventListener:(k,f)=>handlers[k]=f,getContext:()=>({putImageData: im=>canvas.last=im.data})};
        const nodes={"scene-data":{textContent: JSON.stringify(scene)}, "viewport":canvas,
                     "scene-status":status,"zoom-in":{},"zoom-out":{},"reset":{}};
        global.ImageData = class { constructor(data){ this.data=data; } };
        global.requestAnimationFrame = f=>f();
        start({getElementById:id=>nodes[id],addEventListener:(k,f)=>events[k]=f});
        assert.match(status.textContent,/^1 /);
        const first=canvas.last;
        handlers.keydown({key:"ArrowRight",preventDefault(){}});
        assert.notDeepEqual(canvas.last,first);
        events["scene-evidence"]({detail:{id:1,usable_reference:true,confident_identity:true,geometry_sufficient:false}});
        assert.match(status.textContent,/^1 /);
        events["scene-evidence"]({detail:{id:1,usable_reference:false,confident_identity:true,geometry_sufficient:true}});
        assert.match(status.textContent,/^0 /);
        assert.deepEqual(canvas.last,frame(scene,128,96,{yaw:-.10,pitch:-.20,zoom:.82},false).colors);
        """
        path=Path(__file__).resolve().parents[1]/"perception/reconstruction/object_viewer.js"
        subprocess.run(["node","-e",js,str(path)],check=True)

    def test_exports_standalone_and_refuses_overwrite(self):
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder)/"viewer.html"
            args=(np.array([[0.,0.,1.]]),np.array([4]),np.array([[255,0,0]],np.uint8),{},p)
            export_viewer(*args)
            body=p.read_text()
            self.assertIn("scene-data",body)
            self.assertIn("pointermove",body)
            self.assertNotIn("cdn.",body)
            with self.assertRaises(FileExistsError):
                export_viewer(*args)
