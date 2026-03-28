export interface PredictionParams {
  name: string;
  age: string;
  gender: string;
  symptoms?: string;
}

export interface PredictionResult {
  PatientID: string;
  Name: string;
  Age: string;
  Gender: string;
  Symptoms?: string;
  ScanImageURL: string;
  Predictions: {
    resnet: string;
    densenet: string;
    efficientnet: string;
  };
  FinalDiagnosis: string;
  ConfidenceScore: string;
  DateTime: string;
}

export interface ApiResponse {
  success: boolean;
  patient_record: PredictionResult;
  heatmap: string | null;
}
