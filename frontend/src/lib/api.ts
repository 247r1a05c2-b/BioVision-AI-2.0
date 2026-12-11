const API = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";
export type User={id:number;name:string;email:string};
export type Analysis={id:string;domain:string;created_at:string;model?:string;image_sha256?:string;result?:any};
export function token(){if(typeof window==="undefined")return "";return localStorage.getItem("bv_token")||""}
export async function request(path:string,options:RequestInit={}){const headers=new Headers(options.headers);const t=token();if(t)headers.set("Authorization",`Bearer ${t}`);if(!(options.body instanceof FormData)&&options.body)headers.set("Content-Type","application/json");const response=await fetch(API+path,{...options,headers,cache:"no-store"});if(response.status===401&&typeof window!=="undefined"){localStorage.removeItem("bv_token")}const data=response.status===204?null:await response.json().catch(()=>({detail:"Unexpected server response"}));if(!response.ok)throw new Error(data?.detail||"Request failed");return data}

export async function reportBlob(id:string):Promise<Blob>{
 const headers=new Headers();const t=token();if(t)headers.set("Authorization",`Bearer ${t}`);
 const response=await fetch(API+`/analyses/${id}/report`,{headers,cache:"no-store"});
 if(!response.ok){const data=await response.json().catch(()=>({detail:"Report download failed"}));throw new Error(data?.detail||"Report download failed")}
 return response.blob();
}
