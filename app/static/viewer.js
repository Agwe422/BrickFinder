// 3D view of a build, one step at a time, using three.js and its LDraw loader
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';
import { LDrawLoader } from 'three/addons/loaders/LDrawLoader.js';
import { LDrawConditionalLineMaterial } from 'three/addons/materials/LDrawConditionalLineMaterial.js';

// a scene with soft room lighting
function makeScene(renderer) {
  const scene = new THREE.Scene();
  const pmrem = new THREE.PMREMGenerator(renderer);
  scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
  return scene;
}

// point the camera at an object so all of it fits
function fitCamera(camera, object, direction) {
  const box = new THREE.Box3().setFromObject(object);
  const sphere = box.getBoundingSphere(new THREE.Sphere());
  const center = sphere.center;
  // use the narrower of the up-down and left-right view angles
  const vertical = (camera.fov * Math.PI) / 180;
  const horizontal = 2 * Math.atan(Math.tan(vertical / 2) * camera.aspect);
  const distance = sphere.radius / Math.sin(Math.min(vertical, horizontal) / 2);
  camera.position.copy(center).add(direction.clone().normalize().multiplyScalar(distance));
  camera.near = distance / 100;
  camera.far = distance * 100;
  camera.lookAt(center);
  camera.updateProjectionMatrix();
  return center;
}

export class Viewer {
  constructor(container) {
    this.container = container;
    this.renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    this.renderer.setPixelRatio(window.devicePixelRatio);
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    container.appendChild(this.renderer.domElement);

    this.scene = makeScene(this.renderer);
    this.camera = new THREE.PerspectiveCamera(40, 1, 1, 10000);
    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.autoRotateSpeed = 1.5;

    // small second renderer for the pictures of single pieces
    this.thumbRenderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, preserveDrawingBuffer: true });
    this.thumbRenderer.setSize(112, 112);
    this.thumbRenderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.thumbScene = makeScene(this.thumbRenderer);
    this.thumbCamera = new THREE.PerspectiveCamera(30, 1, 1, 10000);

    this.model = null;
    this.originals = new WeakMap(); // mesh -> its normal material
    this.fadedCache = new Map(); // material -> see-through copy
    this.partImages = {};

    new ResizeObserver(() => this.resize()).observe(container);
    this.resize();
    this.renderer.setAnimationLoop(() => {
      this.controls.update();
      this.renderer.render(this.scene, this.camera);
    });
  }

  resize() {
    const w = this.container.clientWidth;
    const h = this.container.clientHeight;
    this.renderer.setSize(w, h);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
  }

  async load(url) {
    if (this.model) {
      this.scene.remove(this.model);
      this.model = null;
    }
    this.partImages = {};

    const loader = new LDrawLoader();
    loader.setConditionalLineMaterial(LDrawConditionalLineMaterial);
    await loader.preloadMaterials('/LDConfig.ldr');
    const text = await (await fetch(url)).text();
    const model = await new Promise((resolve, reject) => loader.parse(text, resolve, reject));

    model.rotation.x = Math.PI; // LDraw's y axis points down
    this.scene.add(model);
    this.model = model;

    model.traverse(obj => {
      if (obj.material) this.originals.set(obj, obj.material);
    });
    this.makePartImages();

    this.controls.target.copy(fitCamera(this.camera, model, new THREE.Vector3(0.9, 0.8, 1.2)));
    this.numSteps = model.userData.numBuildingSteps;
  }

  // show the parts up to this step. parts from earlier steps are see-through so the new ones stand out
  showStep(step) {
    this.controls.autoRotate = false;
    for (const part of this.model.children) {
      const partStep = part.userData.buildingStep;
      part.visible = partStep <= step;
      this.setFaded(part, partStep < step);
    }
  }

  // the finished model, spinning
  showAll() {
    for (const part of this.model.children) {
      part.visible = true;
      this.setFaded(part, false);
    }
    this.controls.autoRotate = true;
  }

  setFaded(part, faded) {
    part.traverse(obj => {
      if (obj.isLineSegments) {
        obj.visible = !faded; // hide the outlines of old parts
      } else if (obj.isMesh) {
        const original = this.originals.get(obj);
        if (!faded) obj.material = original;
        else obj.material = Array.isArray(original) ? original.map(m => this.faded(m)) : this.faded(original);
      }
    });
  }

  faded(material) {
    if (!this.fadedCache.has(material)) {
      const copy = material.clone();
      copy.transparent = true;
      copy.opacity = 0.18;
      copy.depthWrite = false;
      this.fadedCache.set(material, copy);
    }
    return this.fadedCache.get(material);
  }

  // a small picture of every different piece (part + color) in the build
  makePartImages() {
    for (const part of this.model.children) {
      const key = part.name.replace(/\.dat$/i, '') + '|' + part.userData.colorCode;
      if (this.partImages[key]) continue;

      const copy = part.clone();
      copy.position.set(0, 0, 0);
      copy.quaternion.identity();
      copy.visible = true;
      const holder = new THREE.Group();
      holder.rotation.x = Math.PI;
      holder.add(copy);

      this.thumbScene.add(holder);
      fitCamera(this.thumbCamera, holder, new THREE.Vector3(1, 0.9, 1.4));
      this.thumbRenderer.render(this.thumbScene, this.thumbCamera);
      this.partImages[key] = this.thumbRenderer.domElement.toDataURL();
      this.thumbScene.remove(holder);
    }
  }

  partImage(part, color) {
    return this.partImages[part + '|' + color] || null;
  }
}
