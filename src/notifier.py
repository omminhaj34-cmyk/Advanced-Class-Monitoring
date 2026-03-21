import os
import requests
from twilio.rest import Client

class WhatsAppNotifier:
    def __init__(self):
        # 🔴 Replace these with your real Twilio credentials
        self.account_sid = os.environ.get("TWILIO_ACCOUNT_SID", "your_account_sid")
        self.auth_token = os.environ.get("TWILIO_AUTH_TOKEN", "your_auth_token")

        self.client = Client(self.account_sid, self.auth_token)

        # Twilio WhatsApp sandbox number
        self.from_whatsapp = "whatsapp:+14155238886"

        # Teacher's WhatsApp number (with country code)
        self.to_whatsapp = "whatsapp:+917034613604"

    def upload_image(self, image_path):
        """Upload image to catbox.moe anonymously and return the public URL"""
        try:
            with open(image_path, 'rb') as f:
                response = requests.post(
                    'https://catbox.moe/user/api.php',
                    data={'reqtype': 'fileupload'},
                    files={'fileToUpload': f}
                )
            if response.status_code == 200:
                public_url = response.text.strip()
                print(f"Uploaded to Catbox: {public_url}")
                return public_url
            print(f"Failed to upload image. Status code: {response.status_code}")
        except Exception as e:
            print(f"Error uploading image: {e}")
        return None

    def send(self, message, image_path=None):
        media_url = None
        if image_path:
            media_url = self.upload_image(image_path)
            
        message_kwargs = {
            "from_": self.from_whatsapp,
            "to": self.to_whatsapp,
            "body": f"🚨 Classroom Monitoring Alert\n{message}"
        }
        
        if media_url:
            message_kwargs["media_url"] = [media_url]

        try:
            message_instance = self.client.messages.create(**message_kwargs)
            print(f"Twilio message sent successfully! SID: {message_instance.sid}")
        except Exception as e:
            print(f"Twilio failed to send message! Error: {e}")