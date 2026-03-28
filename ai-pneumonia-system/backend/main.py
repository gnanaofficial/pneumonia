from fastapi import FastAPI, UploadFile, File, Form, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from services import StorageService, DatabaseService
from inference import PredictionEngine
import json
import smtplib
from email.message import EmailMessage
import base64
import os
app = FastAPI(title="Pneumonia Detection API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

storage = StorageService()
db = DatabaseService()
engine = PredictionEngine()

@app.get("/")
def read_root():
    return {"message": "Welcome to the AI Pneumonia Detection API"}

@app.get("/health")
def health_check():
    return {"status": "ok"}

@app.post("/api/predict")
async def predict_pneumonia(
    name: str = Form(""),
    age: str = Form(""),
    gender: str = Form(""),
    symptoms: str = Form(""),
    xray_image: UploadFile = File(...),
    ct_image: UploadFile = File(...)
):
    try:
        xray_contents = await xray_image.read()
        ct_contents = await ct_image.read()
        
        # 1. Image Validation and Prediction
        prediction_results = engine.predict(xray_contents, ct_contents)
        
        # 2. Upload Image to Storage (Mock R2) - Using X-Ray as primary image for now
        image_url = storage.upload_image(xray_contents, xray_image.filename)
        
        # 3. Save to Database (Mock Firestore)
        record_data = {
            "Name": name,
            "Age": age,
            "Gender": gender,
            "Symptoms": symptoms,
            "ScanImageURL": image_url,
            "Predictions": prediction_results["models"],
            "FinalDiagnosis": prediction_results["final_diagnosis"],
            "ConfidenceScore": prediction_results["confidence"]
        }
        
        saved_record = db.save_patient_record(record_data)
        
        return {
            "success": True,
            "patient_record": saved_record,
            "heatmap": prediction_results["heatmap_base64"]
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.get("/api/history")
def get_history():
    return {"success": True, "history": db.get_patient_history()}

def send_email_background(recipient_email: str, pdf_bytes: bytes):
    try:
        msg = EmailMessage()
        msg['Subject'] = 'Your AI Pneumonia Detection Results'
        msg['From'] = 'noreply@pneumonia-ai.com'
        msg['To'] = recipient_email
        msg.set_content('Attached is your AI Pneumonia Detection report.')
        
        msg.add_attachment(
            pdf_bytes, 
            maintype='application', 
            subtype='pdf', 
            filename='Pneumonia_Detection_Report.pdf'
        )
        
        # This is mock SMTP setup for local prototyping.
        # Ensure to replace with actual production SMTP (e.g. SendGrid, Gmail SMTP)
        # with smtplib.SMTP('smtp.mailtrap.io', 2525) as server:
        #     server.login("user", "password")
        #     server.send_message(msg)
        print(f"Mock: Email sent successfully to {recipient_email} with PDF attachment.")
    except Exception as e:
        print(f"Email failed to send: {e}")

@app.post("/api/email")
async def email_results(
    background_tasks: BackgroundTasks,
    email: str = Form(...),
    pdf_base64: str = Form(...)
):
    try:
        # Remove data URI prefix if present
        if ',' in pdf_base64:
            pdf_base64 = pdf_base64.split(',', 1)[1]
            
        pdf_bytes = base64.b64decode(pdf_base64)
        
        # Send Email in Background
        background_tasks.add_task(send_email_background, email, pdf_bytes)
        
        return {"success": True, "message": "Email queued successfully"}
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to process email: {str(e)}")
