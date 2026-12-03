import { useEffect, useRef } from 'react';

export default function HomeCamera({ active }: { active: boolean }) {
  const host = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const slot = host.current;
    if (!slot || !active || matchMedia('(prefers-reduced-motion: reduce)').matches) return;
    let stopped = false;
    let dispose: (() => void) | undefined;
    void Promise.all([import('three'), import('three/examples/jsm/loaders/GLTFLoader.js')]).then(([THREE, {GLTFLoader}]) => {
      if (stopped) return;
      const renderer = new THREE.WebGLRenderer({ alpha: true, antialias: true });
      renderer.setPixelRatio(Math.min(devicePixelRatio, 1.5));
      renderer.outputEncoding = THREE.sRGBEncoding;
      renderer.toneMapping = THREE.ACESFilmicToneMapping;
      const scene = new THREE.Scene();
      const camera = new THREE.PerspectiveCamera(28, 1, 0.1, 40);
      camera.position.set(3.7, 2.0, 7.4);
      camera.lookAt(0, 0, 0);
      const rig = new THREE.Group();
      scene.add(rig);
      scene.add(new THREE.HemisphereLight(0xf2fbff, 0x9fadc8, 2.2));
      const key = new THREE.DirectionalLight(0xfff5e5, 2.5);
      key.position.set(-4, 5, 6);
      scene.add(key);
      const rim = new THREE.DirectionalLight(0xb8deff, 2.8);
      rim.position.set(6, 3, -4);
      scene.add(rim);
      let frame = 0;
      let targetX = 0, targetY = 0;
      const draw = () => {
        frame = 0;
        if (stopped || !rig.children.length) return;
        rig.rotation.x += (targetX - rig.rotation.x) * .19;
        rig.rotation.y += (targetY - rig.rotation.y) * .19;
        renderer.render(scene, camera);
        if (Math.abs(targetX - rig.rotation.x) + Math.abs(targetY - rig.rotation.y) > .001) queue();
      };
      const queue = () => { if (!frame) frame = requestAnimationFrame(draw); };
      const resize = new ResizeObserver(() => {
        if (!slot.clientWidth || !slot.clientHeight) return;
        camera.aspect = slot.clientWidth / slot.clientHeight;
        camera.updateProjectionMatrix();
        renderer.setSize(slot.clientWidth, slot.clientHeight);
        queue();
      });
      const pointer = (e: PointerEvent) => {
        if (e.pointerType === 'touch') return;
        const box = slot.getBoundingClientRect();
        targetX = ((e.clientY - box.y) / box.height - .5) * .11;
        targetY = ((e.clientX - box.x) / box.width - .5) * .32;
        queue();
      };
      const reset = () => { targetX = targetY = 0; queue(); };
      const releaseModel = (model: any) => {
        model.traverse((node: any) => {
          node.geometry?.dispose();
          for (const material of Array.isArray(node.material) ? node.material : [node.material]) {
            if (!material) continue;
            for (const value of Object.values(material)) if (value instanceof THREE.Texture) (value as { dispose(): void }).dispose();
            material.dispose();
          }
        });
      };
      renderer.domElement.setAttribute('aria-hidden', 'true');
      slot.append(renderer.domElement);
      resize.observe(slot);
      slot.addEventListener('pointermove', pointer, { passive: true });
      slot.addEventListener('pointerleave', reset);
      dispose = () => {
        resize.disconnect();
        cancelAnimationFrame(frame);
        slot.removeEventListener('pointermove', pointer);
        slot.removeEventListener('pointerleave', reset);
        releaseModel(rig);
        renderer.dispose();
        renderer.domElement.remove();
        delete slot.dataset.ready;
      };
      new GLTFLoader().load('/camera/antique-camera.glb', ({scene: model}: {scene: any}) => {
        if (stopped) { releaseModel(model); return; }
        const box = new THREE.Box3().setFromObject(model);
        const center = box.getCenter(new THREE.Vector3());
        const size = box.getSize(new THREE.Vector3());
        const scale = 3.1 / Math.max(size.x, size.y, size.z);
        model.scale.setScalar(scale);
        model.position.copy(center.multiplyScalar(-scale));
        rig.add(model);
        draw();
        slot.dataset.ready = 'true';
      }, undefined, () => { /* Keep the rendered poster if the model is unavailable. */ });
    }).catch(() => { /* The poster also covers blocked WebGL contexts. */ });
    return () => { stopped = true; dispose?.(); };
  }, [active]);

  return <div className="home-camera" ref={host} role="img" aria-label="复古皮腔相机">
    <picture>
      <source media="(max-width: 600px)" srcSet="/camera/antique-compact.webp"/>
      <img src="/camera/antique-wide.webp" alt="" decoding="async"/>
    </picture>
  </div>;
}
