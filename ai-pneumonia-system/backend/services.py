import uuid
from datetime import datetime

class StorageService:
    def __init__(self):
        self.mock_db = {}

    def upload_image(self, file_bytes: bytes, filename: str) -> str:
        file_id = str(uuid.uuid4())
        ext = filename.split('.')[-1]
        mock_url = f"https://mock-storage.local/{file_id}.{ext}"
        self.mock_db[mock_url] = file_bytes
        return mock_url

class DatabaseService:
    def __init__(self):
        self.mock_firestore = []

    def save_patient_record(self, data: dict):
        record = data.copy()
        record['PatientID'] = str(uuid.uuid4())
        record['DateTime'] = datetime.now().isoformat()
        self.mock_firestore.append(record)
        return record
        
    def get_patient_history(self):
        return self.mock_firestore
