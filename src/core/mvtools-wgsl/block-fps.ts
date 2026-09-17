// SPDX-License-Identifier: GPL-2.0-or-later
// Fixed MVT_LQ BlockFPS mode 3 synthesis for 8-bit YUV420, pel=1, overlap=0.

import type { MVTSuperPyramid } from './super-pyramid';
import { MVTLqBlockFpsOcclusionMask } from './block-fps-masks';
import { MVT_LQ_PROFILE } from './mvt-lq-profile';

const BLOCK_FPS_SHADER = `
struct Params {
  width: u32, height: u32, blockWidth: u32, blockHeight: u32,
  time256: u32, blockSize: u32, analysisWidth: u32, analysisHeight: u32,
  maskSourceWidth: u32, maskSourceHeight: u32, _padding0: u32, _padding1: u32,
  vectorScaleX: f32, vectorScaleY: f32, _padding2: u32, _padding3: u32,
}
@group(0) @binding(0) var sourceY: texture_2d<u32>;
@group(0) @binding(1) var sourceU: texture_2d<u32>;
@group(0) @binding(2) var sourceV: texture_2d<u32>;
@group(0) @binding(3) var referenceY: texture_2d<u32>;
@group(0) @binding(4) var referenceU: texture_2d<u32>;
@group(0) @binding(5) var referenceV: texture_2d<u32>;
@group(0) @binding(6) var<storage, read> backwardVectors: array<vec4<i32>>;
@group(0) @binding(7) var<storage, read> forwardVectors: array<vec4<i32>>;
@group(0) @binding(8) var<storage, read> maskB: array<u32>;
@group(0) @binding(9) var<storage, read> maskF: array<u32>;
@group(0) @binding(10) var outputY: texture_storage_2d<r32uint, write>;
@group(0) @binding(11) var outputU: texture_storage_2d<r32uint, write>;
@group(0) @binding(12) var outputV: texture_storage_2d<r32uint, write>;
@group(0) @binding(13) var<uniform> params: Params;
@group(0) @binding(14) var<storage, read> sceneCountB: array<u32>;
@group(0) @binding(15) var<storage, read> sceneCountF: array<u32>;

fn loadClamped(texture: texture_2d<u32>, position: vec2<i32>) -> u32 {
  let size=vec2<i32>(textureDimensions(texture));
  return textureLoad(texture,clamp(position,vec2<i32>(0),size-1),0).r;
}
fn resizeAxis(coordinate:u32,destinationSize:u32,sourceSize:u32)->vec2<u32>{
  let position=(f32(coordinate)+0.5)*f32(sourceSize)/f32(destinationSize);
  if(position<=0.5){return vec2<u32>(0,0);}
  if(position>=f32(sourceSize)-0.5){return vec2<u32>(sourceSize-2u,16384u);}
  let offset=u32(position-0.5);
  return vec2<u32>(offset,u32((position-0.5-f32(offset))*16384.0));
}
fn maskAt(maskIndex:u32,x:u32,y:u32,destinationWidth:u32,destinationHeight:u32)->u32{
  let horizontal=resizeAxis(x,destinationWidth,params.maskSourceWidth);
  let vertical=resizeAxis(y,destinationHeight,params.maskSourceHeight);
  let x0=min(horizontal.x,params.blockWidth-1u);let x1=min(horizontal.x+1u,params.blockWidth-1u);
  let y0=min(vertical.x,params.blockHeight-1u);let y1=min(vertical.x+1u,params.blockHeight-1u);
  var tl=0u;var tr=0u;var bl=0u;var br=0u;
  if(maskIndex==0u){tl=maskB[y0*params.blockWidth+x0];tr=maskB[y0*params.blockWidth+x1];bl=maskB[y1*params.blockWidth+x0];br=maskB[y1*params.blockWidth+x1];}
  else{tl=maskF[y0*params.blockWidth+x0];tr=maskF[y0*params.blockWidth+x1];bl=maskF[y1*params.blockWidth+x0];br=maskF[y1*params.blockWidth+x1];}
  let topWeight=16384u-vertical.y;
  let left=(tl*topWeight+bl*vertical.y+8192u)>>14u;
  let right=(tr*topWeight+br*vertical.y+8192u)>>14u;
  return (left*(16384u-horizontal.y)+right*horizontal.y+8192u)>>14u;
}
fn synthesize(source:texture_2d<u32>,reference:texture_2d<u32>,position:vec2<u32>,planeRatio:u32)->u32{
  let sceneThreshold=130u*params.blockWidth*params.blockHeight/256u;
  if(sceneCountB[0]>sceneThreshold||sceneCountF[0]>sceneThreshold){
    let a=loadClamped(source,vec2<i32>(position));let b=loadClamped(reference,vec2<i32>(position));
    return (a*(256u-params.time256)+b*params.time256)>>8u;
  }
  let nativeAnalysis=params.analysisWidth==params.width&&params.analysisHeight==params.height;
  let lumaPosition=position*planeRatio;
  let analysisPosition=select(vec2<u32>(
      min(params.analysisWidth-1u,u32(f32(lumaPosition.x)*f32(params.analysisWidth)/f32(params.width))),
      min(params.analysisHeight-1u,u32(f32(lumaPosition.y)*f32(params.analysisHeight)/f32(params.height)))
    ),lumaPosition,nativeAnalysis);
  let block=analysisPosition/params.blockSize;
  if(block.x>=params.blockWidth||block.y>=params.blockHeight){
    let a=loadClamped(source,vec2<i32>(position));let b=loadClamped(reference,vec2<i32>(position));
    return (a*(256u-params.time256)+b*params.time256)>>8u;
  }
  let index=block.y*params.blockWidth+block.x;
  let backward=backwardVectors[index].xy;
  let forward=forwardVectors[index].xy;
  let backwardShift=(backward*i32(256u-params.time256))>>vec2<u32>(8);
  let forwardShift=(forward*i32(params.time256))>>vec2<u32>(8);
  var referencePosition:vec2<i32>;
  var sourcePosition:vec2<i32>;
  if(nativeAnalysis){
    let planeBlockSize=params.blockSize/planeRatio;
    let originLuma=vec2<i32>(block*params.blockSize);
    let local=vec2<i32>(position-block*planeBlockSize);
    referencePosition=(originLuma+backwardShift)/i32(planeRatio)+local;
    sourcePosition=(originLuma+forwardShift)/i32(planeRatio)+local;
  }else{
    let scale=vec2<f32>(params.vectorScaleX,params.vectorScaleY)/f32(planeRatio);
    referencePosition=vec2<i32>(position)+vec2<i32>(round(vec2<f32>(backwardShift)*scale));
    sourcePosition=vec2<i32>(position)+vec2<i32>(round(vec2<f32>(forwardShift)*scale));
  }
  let mcb=loadClamped(reference,referencePosition);
  let mcf=loadClamped(source,sourcePosition);
  let destinationSize=textureDimensions(source);
  let maskb=maskAt(0u,position.x,position.y,destinationSize.x,destinationSize.y);
  let maskf=maskAt(1u,position.x,position.y,destinationSize.x,destinationSize.y);
  let b=((maskb*mcf+(255u-maskb)*mcb+255u)>>8u);
  let f=((maskf*mcb+(255u-maskf)*mcf+255u)>>8u);
  return (b*params.time256+f*(256u-params.time256))>>8u;
}
@compute @workgroup_size(8,8)
fn main(@builtin(global_invocation_id) id:vec3<u32>){
  if(id.x<params.width&&id.y<params.height){textureStore(outputY,id.xy,vec4<u32>(synthesize(sourceY,referenceY,id.xy,1u),0,0,0));}
  if(id.x<params.width/2u&&id.y<params.height/2u){
    textureStore(outputU,id.xy,vec4<u32>(synthesize(sourceU,referenceU,id.xy,2u),0,0,0));
    textureStore(outputV,id.xy,vec4<u32>(synthesize(sourceV,referenceV,id.xy,2u),0,0,0));
  }
}
`;

export class MVTLqBlockFps {
  public readonly y: GPUTexture;
  public readonly u: GPUTexture;
  public readonly v: GPUTexture;
  private readonly backwardMask: MVTLqBlockFpsOcclusionMask;
  private readonly forwardMask: MVTLqBlockFpsOcclusionMask;
  private readonly pipeline: GPUComputePipeline;
  private readonly params: GPUBuffer;
  private readonly blockWidth: number;
  private readonly blockHeight: number;

  public constructor(
    private readonly device:GPUDevice,
    public readonly width:number,
    public readonly height:number,
    private readonly analysisWidth=width,
    private readonly analysisHeight=height,
  ){
    this.blockWidth=Math.floor(analysisWidth/MVT_LQ_PROFILE.recalculate.blockSize);
    this.blockHeight=Math.floor(analysisHeight/MVT_LQ_PROFILE.recalculate.blockSize);
    this.backwardMask=new MVTLqBlockFpsOcclusionMask(device,this.blockWidth,this.blockHeight);
    this.forwardMask=new MVTLqBlockFpsOcclusionMask(device,this.blockWidth,this.blockHeight);
    const usage=GPUTextureUsage.STORAGE_BINDING|GPUTextureUsage.TEXTURE_BINDING|GPUTextureUsage.COPY_SRC;
    this.y=device.createTexture({size:[width,height],format:'r32uint',usage});
    this.u=device.createTexture({size:[width/2,height/2],format:'r32uint',usage});
    this.v=device.createTexture({size:[width/2,height/2],format:'r32uint',usage});
    this.params=device.createBuffer({size:64,usage:GPUBufferUsage.UNIFORM|GPUBufferUsage.COPY_DST});
    this.pipeline=device.createComputePipeline({layout:'auto',compute:{module:device.createShaderModule({code:BLOCK_FPS_SHADER}),entryPoint:'main'}});
  }

  public encode(encoder:GPUCommandEncoder,source:MVTSuperPyramid,reference:MVTSuperPyramid,backwardVectors:GPUBuffer,forwardVectors:GPUBuffer,time256:number):void{
    this.backwardMask.encode(encoder,backwardVectors,256-time256,true);
    this.forwardMask.encode(encoder,forwardVectors,time256,false);
    const rawParams=new ArrayBuffer(64);
    const integers=new Uint32Array(rawParams);
    integers.set([
      this.width,this.height,this.blockWidth,this.blockHeight,time256,
      MVT_LQ_PROFILE.recalculate.blockSize,this.analysisWidth,this.analysisHeight,
      Math.ceil(this.analysisWidth/MVT_LQ_PROFILE.recalculate.blockSize),
      Math.ceil(this.analysisHeight/MVT_LQ_PROFILE.recalculate.blockSize),
    ]);
    const floats=new Float32Array(rawParams);
    floats[12]=this.width/this.analysisWidth;
    floats[13]=this.height/this.analysisHeight;
    this.device.queue.writeBuffer(this.params,0,rawParams);
    const pass=encoder.beginComputePass();pass.setPipeline(this.pipeline);
    pass.setBindGroup(0,this.device.createBindGroup({layout:this.pipeline.getBindGroupLayout(0),entries:[
      {binding:0,resource:source.levels[0].y.createView()},{binding:1,resource:source.levels[0].u.createView()},{binding:2,resource:source.levels[0].v.createView()},
      {binding:3,resource:reference.levels[0].y.createView()},{binding:4,resource:reference.levels[0].u.createView()},{binding:5,resource:reference.levels[0].v.createView()},
      {binding:6,resource:{buffer:backwardVectors}},{binding:7,resource:{buffer:forwardVectors}},
      {binding:8,resource:{buffer:this.backwardMask.buffer}},{binding:9,resource:{buffer:this.forwardMask.buffer}},
      {binding:10,resource:this.y.createView()},{binding:11,resource:this.u.createView()},{binding:12,resource:this.v.createView()},
      {binding:13,resource:{buffer:this.params}},
      {binding:14,resource:{buffer:this.backwardMask.sceneCount}},{binding:15,resource:{buffer:this.forwardMask.sceneCount}},
    ]}));pass.dispatchWorkgroups(Math.ceil(this.width/8),Math.ceil(this.height/8));pass.end();
  }

  public destroy():void{this.backwardMask.destroy();this.forwardMask.destroy();this.params.destroy();this.y.destroy();this.u.destroy();this.v.destroy();}
}
