from transformers import (
    AutoModel,
    AutoProcessor,
    AutoTokenizer,
    AutoImageProcessor,
)

class TextModel:
    def __init__(self, model_id):
        self.model = AutoModel.from_pretrained(model_id, trust_remote_code=True).to('cuda')
        if hasattr(self.model, 'text_model'):
            self.model = self.model.text_model
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    
    def tokenize(self, text):
        return self.tokenizer(text, return_tensors='pt', padding=True, truncation=True)
    
    def encode(self, text_inputs):
        return self.model(**text_inputs)['pooler_output']

class VisionModel:
    def __init__(self, model_id):
        self.model = AutoModel.from_pretrained(model_id).to('cuda')
        if hasattr(self.model, 'vision_model'):
            self.model = self.model.vision_model
        self.processor = AutoImageProcessor.from_pretrained(model_id)
    
    def preprocess(self, image):
        return self.processor(images=image, return_tensors='pt')
    
    def encode(self, image_inputs):
        return self.model(**image_inputs)['pooler_output']