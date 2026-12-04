import axios from 'axios';
export const api = axios.create({baseURL: (import.meta as unknown as {env: Record<string,string>}).env.VITE_API_BASE_URL || '/api', timeout: 30000});
export function errorMessage(e: unknown): string {
 if(axios.isAxiosError(e)) { const d=e.response?.data?.detail; return typeof d==='string' ? d : Array.isArray(d) ? d.map(x=>`${x.loc.at(-1)}: ${x.msg}`).join('; ') : 'The API is unavailable. Start the backend and try again.'; }
 return 'Something went wrong. Please try again.';
}
export type Prediction = {id:string; created_at:string; prediction:number; prediction_label:string; probability:number; probability_no_difficulty:number; risk_category:string; threshold:number; model_version:string; explanation:string};
export type Metric = {model:string; accuracy:number; precision:number; recall:number; f1:number; roc_auc:number; pr_auc:number; cv_mean?:number; cv_std?:number};
export type Metrics = {comparison:Metric[]; selected_model:string; test:Metric; confusion_matrix:number[][]; roc:{fpr:number;tpr:number}[]; precision_recall:{recall:number;precision:number}[]; importance:{feature:string;importance:number}[]; threshold:number; diversity?:unknown};
export type Dataset = {rows:number; original_rows:number; columns:number; positive:number; negative:number; duplicates:number; missing:{feature:string;percent:number}[]};
