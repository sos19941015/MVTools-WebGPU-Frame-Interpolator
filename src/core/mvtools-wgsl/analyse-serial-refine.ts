// SPDX-License-Identifier: GPL-2.0-or-later
// Serial PseudoEPZ parity pass. MVTools' meander predictors form a strict
// block-to-block dependency chain, so one workgroup intentionally walks it.

import type { MVTSuperLevel } from './super-pyramid';
import { withOptionalSubgroupReduction } from './wgsl-reduction';

const GLOBAL_COUNTS_SHADER = `
struct Params { blockWidth: u32, blockHeight: u32, _padding0: u32, _padding1: u32, }
@group(0) @binding(0) var<storage, read> vectors: array<vec4<i32>>;
@group(0) @binding(1) var<storage, read_write> counts: array<vec2<u32>>;
@group(0) @binding(2) var<uniform> params: Params;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let count=params.blockWidth*params.blockHeight;
  if(id.x>=count){return;}
  var occurrencesX=0u;var occurrencesY=0u;
  for(var j=0u;j<count;j++){
    occurrencesX+=select(0u,1u,vectors[j].x==vectors[id.x].x);
    occurrencesY+=select(0u,1u,vectors[j].y==vectors[id.x].y);
  }
  counts[id.x]=vec2<u32>(occurrencesX,occurrencesY);
}
`;

const GLOBAL_SELECT_SHADER = `
struct Params { blockWidth: u32, blockHeight: u32, _padding0: u32, _padding1: u32, }
@group(0) @binding(0) var<storage, read> vectors: array<vec4<i32>>;
@group(0) @binding(1) var<storage, read> counts: array<vec2<u32>>;
@group(0) @binding(2) var<storage, read_write> output: array<vec2<i32>>;
@group(0) @binding(3) var<uniform> params: Params;
@compute @workgroup_size(1)
fn main() {
  var modeX=vectors[0].x;var modeY=vectors[0].y;
  var modeXCount=0u;var modeYCount=0u;
  let count=params.blockWidth*params.blockHeight;
  for(var i=0u;i<count;i++){
    let candidate=vectors[i].x;let occurrences=counts[i].x;
    if(occurrences>modeXCount||(occurrences==modeXCount&&candidate<modeX)){modeX=candidate;modeXCount=occurrences;}
    let candidateY=vectors[i].y;let occurrencesY=counts[i].y;
    if(occurrencesY>modeYCount||(occurrencesY==modeYCount&&candidateY<modeY)){modeY=candidateY;modeYCount=occurrencesY;}
  }
  var sum=vec2<i32>(0);var selected=0i;
  for(var i=0u;i<count;i++){
    let value=vectors[i].xy;
    if(abs(value.x-modeX)<6&&abs(value.y-modeY)<6){sum+=value;selected++;}
  }
  if(selected>0){output[0]=(sum*2)/selected;}
  else{output[0]=vec2<i32>(modeX,modeY)*2;}
}
`;

const SERIAL_REFINE_SHADER = `
struct Params {
  blockWidth: u32, blockHeight: u32, coarseBlockWidth: u32, coarseBlockHeight: u32,
  blockSize: u32, searchRadius: i32, lambda: u32, lsad: u32,
  penaltyNew: u32, penaltyZero: u32, searchMode: u32, padding: u32,
  sliceWidth: u32, useChroma: u32, _padding1: u32, _padding2: u32,
}
@group(0) @binding(0) var sourceY: texture_2d<u32>;
@group(0) @binding(1) var sourceU: texture_2d<u32>;
@group(0) @binding(2) var sourceV: texture_2d<u32>;
@group(0) @binding(3) var referenceY: texture_2d<u32>;
@group(0) @binding(4) var referenceU: texture_2d<u32>;
@group(0) @binding(5) var referenceV: texture_2d<u32>;
@group(0) @binding(6) var<storage, read> coarseVectors: array<vec4<i32>>;
@group(0) @binding(7) var<storage, read_write> vectors: array<vec4<i32>>;
@group(0) @binding(8) var<uniform> params: Params;
@group(0) @binding(9) var<storage, read> globalPredictorBuffer: array<vec2<i32>>;

var<workgroup> totalSad: atomic<u32>;
var<workgroup> predictor: vec4<i32>;
var<workgroup> candidatePredictors: array<vec4<i32>, 4>;
var<workgroup> candidateEnabled: array<u32, 4>;
var<workgroup> predictorEnabled: u32;
var<workgroup> bestVector: vec2<i32>;
var<workgroup> bestSad: u32;
var<workgroup> bestCost: u32;
var<workgroup> blockLambda: u32;
var<workgroup> searchCenter: vec2<i32>;
var<workgroup> direction: i32;
var<workgroup> lastDirection: i32;
var<workgroup> badCount: u32;
var<workgroup> foundSad: u32;

fn loadClamped(texture: texture_2d<u32>, position: vec2<i32>) -> u32 {
  let size = vec2<i32>(textureDimensions(texture));
  return textureLoad(texture, clamp(position, vec2<i32>(0), size - 1), 0).r;
}
fn isVectorOk(candidate: vec2<i32>, origin: vec2<i32>) -> bool {
  let size=vec2<i32>(textureDimensions(referenceY));let padding=i32(params.padding);let blockSize=i32(params.blockSize);
  return all(candidate>=-origin-vec2<i32>(padding))&&all(candidate<=size-origin-vec2<i32>(blockSize)+vec2<i32>(padding-1));
}
fn coarseAt(position: vec2<i32>) -> vec4<i32> {
  let safe = clamp(position, vec2<i32>(0), vec2<i32>(i32(params.coarseBlockWidth), i32(params.coarseBlockHeight)) - 1);
  return coarseVectors[u32(safe.y) * params.coarseBlockWidth + u32(safe.x)];
}
fn interpolatedPredictor(block: vec2<i32>) -> vec4<i32> {
  let i = min(block.x, i32(params.coarseBlockWidth * 2u) - 1);
  let j = min(block.y, i32(params.coarseBlockHeight * 2u) - 1);
  let offx = -1 + 2 * (i & 1);
  let offy = -1 + 2 * (j & 1);
  let center = vec2<i32>(i / 2, j / 2);
  var v1 = coarseAt(center); var v2 = v1; var v3 = v1; var v4 = v1;
  let edgeX = i == 0 || i >= i32(params.coarseBlockWidth * 2u) - 1;
  let edgeY = j == 0 || j >= i32(params.coarseBlockHeight * 2u) - 1;
  if (edgeX && !edgeY) { v3 = coarseAt(center + vec2<i32>(0, offy)); v4 = v3; }
  else if (!edgeX && edgeY) { v3 = coarseAt(center + vec2<i32>(offx, 0)); v4 = v3; }
  else if (!edgeX && !edgeY) {
    v2 = coarseAt(center + vec2<i32>(offx, 0));
    v3 = coarseAt(center + vec2<i32>(0, offy));
    v4 = coarseAt(center + vec2<i32>(offx, offy));
  }
  return vec4<i32>((9*v1.x+3*v2.x+3*v3.x+v4.x)>>3,
    (9*v1.y+3*v2.y+3*v3.y+v4.y)>>3,
    (9*v1.z+3*v2.z+3*v3.z+v4.z+8)>>4, 0);
}
fn median3(a: i32, b: i32, c: i32) -> i32 { return max(min(a,b), min(max(a,b),c)); }

fn evaluate(candidate: vec2<i32>, origin: vec2<i32>, localIndex: u32, penalty: u32, directionValue: i32) {
  let valid=isVectorOk(candidate,origin);
  if(localIndex==0u){atomicStore(&totalSad,0u);}workgroupBarrier();
  var sad = 0u;
  for (var pixel=localIndex; pixel<params.blockSize*params.blockSize; pixel+=256u) {
    let offset=vec2<i32>(i32(pixel%params.blockSize),i32(pixel/params.blockSize));
    let a=loadClamped(sourceY,origin+offset); let b=loadClamped(referenceY,origin+candidate+offset);
    sad += select(b-a,a-b,a>b);
  }
  let chromaSize=params.blockSize>>1u;
  if (params.useChroma!=0u&&localIndex<chromaSize*chromaSize) {
    let offset=vec2<i32>(i32(localIndex%chromaSize),i32(localIndex/chromaSize));
    let co=origin/2; let cv=candidate/2;
    let su=loadClamped(sourceU,co+offset); let ru=loadClamped(referenceU,co+cv+offset);
    let sv=loadClamped(sourceV,co+offset); let rv=loadClamped(referenceV,co+cv+offset);
    sad += select(ru-su,su-ru,su>ru)+select(rv-sv,sv-rv,sv>rv);
  }
  atomicAdd(&totalSad,sad);workgroupBarrier();
  if(localIndex==0u){
    let raw=atomicLoad(&totalSad); let d=candidate-predictor.xy; let distance=u32(d.x*d.x+d.y*d.y);
    let direct=(penalty&0x80000000u)!=0u;
    let actualPenalty=penalty&0xffu;
    let motionCost=select((blockLambda*distance)>>8u,0u,direct);
    let cost=raw+((actualPenalty*raw)>>8u)+motionCost;
    if(valid&&cost<bestCost){bestVector=candidate;bestSad=raw;bestCost=cost;if(directionValue!=0){direction=directionValue;}}
  }
  workgroupBarrier();
}

fn diamond(origin: vec2<i32>, localIndex: u32) {
  if(localIndex==0u){direction=15;} workgroupBarrier();
  for(var iteration=0;iteration<64;iteration++){
    if(localIndex==0u){lastDirection=direction;direction=0;searchCenter=bestVector;} workgroupBarrier();
    let previous=workgroupUniformLoad(&lastDirection); if(previous==0){break;}
    if((previous&1)!=0){evaluate(searchCenter+vec2<i32>(1,0),origin,localIndex,params.penaltyNew,1);}
    if((previous&2)!=0){evaluate(searchCenter+vec2<i32>(-1,0),origin,localIndex,params.penaltyNew,2);}
    if((previous&4)!=0){evaluate(searchCenter+vec2<i32>(0,1),origin,localIndex,params.penaltyNew,4);}
    if((previous&8)!=0){evaluate(searchCenter+vec2<i32>(0,-1),origin,localIndex,params.penaltyNew,8);}
    let moved=workgroupUniformLoad(&direction);
    if(moved!=0){
      if(localIndex==0u){lastDirection=direction;searchCenter=bestVector;} workgroupBarrier();
      let axis=workgroupUniformLoad(&lastDirection);
      if((axis&3)!=0){evaluate(searchCenter+vec2<i32>(0,1),origin,localIndex,params.penaltyNew,4);evaluate(searchCenter+vec2<i32>(0,-1),origin,localIndex,params.penaltyNew,8);}
      else{evaluate(searchCenter+vec2<i32>(1,0),origin,localIndex,params.penaltyNew,1);evaluate(searchCenter+vec2<i32>(-1,0),origin,localIndex,params.penaltyNew,2);}
    }else{
      switch(previous){
        case 1:{evaluate(searchCenter+vec2<i32>(1,1),origin,localIndex,params.penaltyNew,5);evaluate(searchCenter+vec2<i32>(1,-1),origin,localIndex,params.penaltyNew,9);}
        case 2:{evaluate(searchCenter+vec2<i32>(-1,1),origin,localIndex,params.penaltyNew,6);evaluate(searchCenter+vec2<i32>(-1,-1),origin,localIndex,params.penaltyNew,10);}
        case 4:{evaluate(searchCenter+vec2<i32>(1,1),origin,localIndex,params.penaltyNew,5);evaluate(searchCenter+vec2<i32>(-1,1),origin,localIndex,params.penaltyNew,6);}
        case 8:{evaluate(searchCenter+vec2<i32>(1,-1),origin,localIndex,params.penaltyNew,9);evaluate(searchCenter+vec2<i32>(-1,-1),origin,localIndex,params.penaltyNew,10);}
        default:{evaluate(searchCenter+vec2<i32>(1,1),origin,localIndex,params.penaltyNew,5);evaluate(searchCenter+vec2<i32>(-1,1),origin,localIndex,params.penaltyNew,6);evaluate(searchCenter+vec2<i32>(1,-1),origin,localIndex,params.penaltyNew,9);evaluate(searchCenter+vec2<i32>(-1,-1),origin,localIndex,params.penaltyNew,10);}
      }
    }
    workgroupBarrier();
  }
}

fn umh(origin: vec2<i32>, localIndex: u32) {
  // Uneven cross around zero.
  for(var i=1;i<24;i+=2){
    evaluate(vec2<i32>(-i,0),origin,localIndex,params.penaltyNew,0);
    evaluate(vec2<i32>(i,0),origin,localIndex,params.penaltyNew,0);
  }
  for(var i=1;i<24;i+=2){
    evaluate(vec2<i32>(0,i),origin,localIndex,params.penaltyNew,0);
    evaluate(vec2<i32>(0,-i),origin,localIndex,params.penaltyNew,0);
  }

  // x264/MVTools multi-hexagon grid, centered at zero.
  let hex4=array<vec2<i32>,16>(
    vec2<i32>(-4,2),vec2<i32>(-4,1),vec2<i32>(-4,0),vec2<i32>(-4,-1),vec2<i32>(-4,-2),
    vec2<i32>(4,-2),vec2<i32>(4,-1),vec2<i32>(4,0),vec2<i32>(4,1),vec2<i32>(4,2),
    vec2<i32>(2,3),vec2<i32>(0,4),vec2<i32>(-2,3),vec2<i32>(-2,-3),vec2<i32>(0,-4),vec2<i32>(2,-3));
  for(var scale=1;scale<=6;scale++){
    for(var point=0u;point<16u;point++){
      evaluate(hex4[point]*scale,origin,localIndex,params.penaltyNew,0);
    }
  }

  // Radius-2 hexagon continuation followed by MVTools' square refine.
  let hex2=array<vec2<i32>,8>(vec2<i32>(-1,-2),vec2<i32>(-2,0),vec2<i32>(-1,2),vec2<i32>(1,2),vec2<i32>(2,0),vec2<i32>(1,-2),vec2<i32>(-1,-2),vec2<i32>(-2,0));
  let mod6m1=array<i32,8>(5,0,1,2,3,4,5,0);
  if(localIndex==0u){searchCenter=bestVector;direction=-2;}workgroupBarrier();
  let firstCenter=workgroupUniformLoad(&searchCenter);
  evaluate(firstCenter+vec2<i32>(-2,0),origin,localIndex,params.penaltyNew,16);
  evaluate(firstCenter+vec2<i32>(-1,2),origin,localIndex,params.penaltyNew,17);
  evaluate(firstCenter+vec2<i32>(1,2),origin,localIndex,params.penaltyNew,18);
  evaluate(firstCenter+vec2<i32>(2,0),origin,localIndex,params.penaltyNew,19);
  evaluate(firstCenter+vec2<i32>(1,-2),origin,localIndex,params.penaltyNew,20);
  evaluate(firstCenter+vec2<i32>(-1,-2),origin,localIndex,params.penaltyNew,21);
  if(localIndex==0u){
    let selected=direction-16;
    if(direction>=15){searchCenter=firstCenter+hex2[selected+1];lastDirection=selected;}else{lastDirection=-2;}
  }workgroupBarrier();
  for(var iteration=1;iteration<12;iteration++){
    let selected=workgroupUniformLoad(&lastDirection);if(selected==-2){break;}
    let center=workgroupUniformLoad(&searchCenter);let odir=mod6m1[selected+1];
    if(localIndex==0u){direction=-2;}workgroupBarrier();
    evaluate(center+hex2[odir],origin,localIndex,params.penaltyNew,15+odir);
    evaluate(center+hex2[odir+1],origin,localIndex,params.penaltyNew,16+odir);
    evaluate(center+hex2[odir+2],origin,localIndex,params.penaltyNew,17+odir);
    if(localIndex==0u){
      if(direction>=15){let next=direction-16;searchCenter=center+hex2[next+1];lastDirection=next;}else{lastDirection=-2;}
    }workgroupBarrier();
  }
  let squareCenter=workgroupUniformLoad(&searchCenter);
  evaluate(squareCenter+vec2<i32>(0,-1),origin,localIndex,params.penaltyNew,0);
  evaluate(squareCenter+vec2<i32>(0,1),origin,localIndex,params.penaltyNew,0);
  evaluate(squareCenter+vec2<i32>(-1,0),origin,localIndex,params.penaltyNew,0);
  evaluate(squareCenter+vec2<i32>(1,0),origin,localIndex,params.penaltyNew,0);
  evaluate(squareCenter+vec2<i32>(-1,-1),origin,localIndex,params.penaltyNew,0);
  evaluate(squareCenter+vec2<i32>(-1,1),origin,localIndex,params.penaltyNew,0);
  evaluate(squareCenter+vec2<i32>(1,-1),origin,localIndex,params.penaltyNew,0);
  evaluate(squareCenter+vec2<i32>(1,1),origin,localIndex,params.penaltyNew,0);
}

@compute @workgroup_size(16,16)
fn main(
  @builtin(workgroup_id) group: vec3<u32>,
  @builtin(local_invocation_index) localIndex:u32,
  // SUBGROUP_PARAMETER
){
  // SUBGROUP_ASSIGN
  let sliced=params.sliceWidth!=0u;
  let effectiveSliceWidth=max(params.sliceWidth,1u);
  let slicesPerRow=select(1u,(params.blockWidth+effectiveSliceWidth-1u)/effectiveSliceWidth,sliced);
  if(group.y!=0u||(!sliced&&group.x!=0u)||group.x>=params.blockHeight*slicesPerRow){return;}
  if(localIndex==0u){
    badCount=0u;
  }
  workgroupBarrier();
  let firstRow=select(0u,group.x/slicesPerRow,sliced);
  let rowEnd=select(params.blockHeight,firstRow+1u,sliced);
  let slice=select(0u,group.x%slicesPerRow,sliced);
  let firstScanX=slice*params.sliceWidth;
  let scanXEnd=select(params.blockWidth,min(params.blockWidth,firstScanX+params.sliceWidth),sliced);
  for(var row=firstRow;row<rowEnd;row++){
    let scanDir=select(1,-1,(row&1u)!=0u);
    for(var scanX=firstScanX;scanX<scanXEnd;scanX++){
      let x=select(scanX,params.blockWidth-1u-scanX,scanDir<0);
      let block=vec2<i32>(i32(x),i32(row)); let index=row*params.blockWidth+x;
      if(localIndex==0u){
        predictor=interpolatedPredictor(block);
        let zero=vec4<i32>(0,0,0,0);
        var p1=zero; var p2=zero; var p3=zero;
        if(scanX>firstScanX){p1=vectors[u32(i32(index)-scanDir)];}
        else if(sliced){p1=predictor;}
        if(row>0u){
          if(sliced){p2=interpolatedPredictor(block+vec2<i32>(0,-1));}
          else{p2=vectors[index-params.blockWidth];}
        }
        let hasSide=(scanDir>0&&x+1u<params.blockWidth)||(scanDir<0&&x>0u);
        if(sliced&&hasSide){
          let sideY=select(-1,1,row+1u<params.blockHeight);
          p3=interpolatedPredictor(block+vec2<i32>(scanDir,sideY));
        }
        else if(row+1u<params.blockHeight&&hasSide){p3=interpolatedPredictor(block+vec2<i32>(scanDir,1));}
        else if(row>0u&&hasSide){p3=vectors[u32(i32(index)-i32(params.blockWidth)+scanDir)];}
        candidatePredictors[1]=p1;candidatePredictors[2]=p2;candidatePredictors[3]=p3;
        candidatePredictors[0]=select(vec4<i32>(median3(p1.x,p2.x,p3.x),median3(p1.y,p2.y,p3.y),max(p1.z,max(p2.z,p3.z)),0),p1,row==0u);
        predictorEnabled=select(1u,0u,sliced&&all(predictor.xy==globalPredictorBuffer[0]));
        for(var p=0u;p<4u;p++){
          var duplicate=all(candidatePredictors[p].xy==globalPredictorBuffer[0])||all(candidatePredictors[p].xy==predictor.xy);
          for(var q=0u;q<p;q++){duplicate=duplicate||all(candidatePredictors[p].xy==candidatePredictors[q].xy);}
          candidateEnabled[p]=select(1u,0u,sliced&&duplicate);
        }
        let ratio=f32(params.lsad)/(f32(params.lsad)+f32(max(predictor.z,0)>>1));
        blockLambda=select(u32(f32(params.lambda)*ratio*ratio),0u,row==0u);
        bestVector=vec2<i32>(0);bestSad=0xffffffffu;bestCost=0xffffffffu;
      }
      workgroupBarrier();
      let origin=vec2<i32>(i32(x*params.blockSize),i32(row*params.blockSize));
      evaluate(vec2<i32>(0),origin,localIndex,params.penaltyZero|0x80000000u,0);
      evaluate(globalPredictorBuffer[0],origin,localIndex,0x80000000u,0);
      if(workgroupUniformLoad(&predictorEnabled)!=0u){evaluate(predictor.xy,origin,localIndex,0x80000000u,0);}
      for(var p=0u;p<4u;p++){
        if(workgroupUniformLoad(&candidateEnabled[p])!=0u){evaluate(candidatePredictors[p].xy,origin,localIndex,0u,0);}
      }
      if(params.searchMode==0u){
        if(localIndex==0u){searchCenter=bestVector;} workgroupBarrier();
        for(var radius=1;radius<=params.searchRadius;radius++){
          for(var offset=-radius+1;offset<radius;offset++){evaluate(searchCenter+vec2<i32>(offset,-radius),origin,localIndex,params.penaltyNew,0);evaluate(searchCenter+vec2<i32>(offset,radius),origin,localIndex,params.penaltyNew,0);}
          for(var offset=-radius+1;offset<radius;offset++){evaluate(searchCenter+vec2<i32>(-radius,offset),origin,localIndex,params.penaltyNew,0);evaluate(searchCenter+vec2<i32>(radius,offset),origin,localIndex,params.penaltyNew,0);}
          evaluate(searchCenter+vec2<i32>(-radius,-radius),origin,localIndex,params.penaltyNew,0);evaluate(searchCenter+vec2<i32>(-radius,radius),origin,localIndex,params.penaltyNew,0);evaluate(searchCenter+vec2<i32>(radius,-radius),origin,localIndex,params.penaltyNew,0);evaluate(searchCenter+vec2<i32>(radius,radius),origin,localIndex,params.penaltyNew,0);
        }
      }else{diamond(origin,localIndex);}
      if(localIndex==0u){foundSad=bestSad;}workgroupBarrier();
      let badThreshold=160000u+(160000u*workgroupUniformLoad(&badCount))/16u;
      if(index>1u&&workgroupUniformLoad(&foundSad)>badThreshold){
        if(localIndex==0u){badCount++;}workgroupBarrier();
        umh(origin,localIndex);
      }
      if(localIndex==0u){vectors[index]=vec4<i32>(bestVector,i32(bestSad),i32(bestCost));}
      workgroupBarrier();
    }
  }
}
`;

export class MVTLqSerialRefiner {
  private readonly pipeline: GPUComputePipeline;
  private readonly globalCountsPipeline: GPUComputePipeline;
  private readonly globalSelectPipeline: GPUComputePipeline;
  public constructor(private readonly device: GPUDevice, useSubgroups = false) {
    this.pipeline = device.createComputePipeline({layout:'auto',compute:{module:device.createShaderModule({code:withOptionalSubgroupReduction(SERIAL_REFINE_SHADER, useSubgroups)}),entryPoint:'main'}});
    this.globalCountsPipeline = device.createComputePipeline({layout:'auto',compute:{module:device.createShaderModule({code:GLOBAL_COUNTS_SHADER}),entryPoint:'main'}});
    this.globalSelectPipeline = device.createComputePipeline({layout:'auto',compute:{module:device.createShaderModule({code:GLOBAL_SELECT_SHADER}),entryPoint:'main'}});
  }
  public encode(encoder:GPUCommandEncoder,source:MVTSuperLevel,reference:MVTSuperLevel,coarse:GPUBuffer,vectors:GPUBuffer,params:GPUBuffer,globalPredictor:GPUBuffer,globalCounts:GPUBuffer,globalParams:GPUBuffer,sliceWidth:number,blockWidth:number,blockHeight:number):void{
    const countsPass=encoder.beginComputePass();countsPass.setPipeline(this.globalCountsPipeline);
    countsPass.setBindGroup(0,this.device.createBindGroup({layout:this.globalCountsPipeline.getBindGroupLayout(0),entries:[
      {binding:0,resource:{buffer:coarse}},{binding:1,resource:{buffer:globalCounts}},{binding:2,resource:{buffer:globalParams}},
    ]}));countsPass.dispatchWorkgroups(Math.ceil((globalCounts.size/8)/64));countsPass.end();
    const selectPass=encoder.beginComputePass();selectPass.setPipeline(this.globalSelectPipeline);
    selectPass.setBindGroup(0,this.device.createBindGroup({layout:this.globalSelectPipeline.getBindGroupLayout(0),entries:[
      {binding:0,resource:{buffer:coarse}},{binding:1,resource:{buffer:globalCounts}},{binding:2,resource:{buffer:globalPredictor}},{binding:3,resource:{buffer:globalParams}},
    ]}));selectPass.dispatchWorkgroups(1);selectPass.end();
    const pass=encoder.beginComputePass();pass.setPipeline(this.pipeline);
    pass.setBindGroup(0,this.device.createBindGroup({layout:this.pipeline.getBindGroupLayout(0),entries:[
      {binding:0,resource:source.y.createView()},{binding:1,resource:source.u.createView()},{binding:2,resource:source.v.createView()},
      {binding:3,resource:reference.y.createView()},{binding:4,resource:reference.u.createView()},{binding:5,resource:reference.v.createView()},
      {binding:6,resource:{buffer:coarse}},{binding:7,resource:{buffer:vectors}},{binding:8,resource:{buffer:params}},
      {binding:9,resource:{buffer:globalPredictor}},
    ]}));pass.dispatchWorkgroups(sliceWidth?Math.ceil(blockWidth/sliceWidth)*blockHeight:1);pass.end();
  }
}
