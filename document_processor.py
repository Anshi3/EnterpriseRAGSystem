import os
from typing import List
from pypdf import PdfReader
from docx import Document
import re

class DocumentProcessor:
# Process pdf aur doc

    def __init__(self,chunk_size:int=100,chunk_overlap:int=200):
        # chunk overlap-is to maintain context
        
        self.chunk_size=chunk_size
        self.chunk_overlap=chunk_overlap
        
    def read_pdf(self,file_path:str)->str:
        # extract text from pdf 
        try:
            reader=PdfReader(file_path)
            text=""
            for page in reader.pages:
                text=text+page.extract_text()+"\n"
            return text
        except Exception as e:
            print(f"Error reading PDF {file_path}: {e}")
            return ""
    
    def read_docx(self, file_path: str) -> str:
        # Extractiong word
        try:
            doc = Document(file_path)
            text = ""
            for paragraph in doc.paragraphs:
                text += paragraph.text + "\n"
            return text
        except Exception as e:
            print(f"Error reading DOCX {file_path}: {e}")
            return ""
        
        
    def read_document(self,file_path:str)->str:
        # detecting file type and appropriate  reader
        file_extension=os.path.splitext(file_path)[1].lower()
        
        if file_extension == '.pdf':
            return self.read_pdf(file_path)
        
        elif file_extension in ['.docx', '.doc']:
            return self.read_docx(file_path)
        else:
            raise ValueError(f"Unsupported file type: {file_extension}")
        
        
        
        
    def clean_text(self,text:str)->str:
        # Cleaning text removing extra spaces
        text=re.sub(r'\s+','',text)   #converting multiple spaces into single
        # Extra new lines 
        text = re.sub(r'\n+', '\n', text)
        return text.strip()
    
    
    
    def create_chunks(self,text:str)->List[str]:
        # Dividing text into chunks 
        
        text=self.clean_text(text)
        chunks=[]
        start=0
        text_length=len(text)
        while start<text_length:
            # End position calculate kro
            end=start+self.chunk_size
            
            
            # if end >text length then adjust
            if end>text_length:
                end=text_length
                
            # Chunk extract kro
            
            
            chunk=text[start:end]
            # if chunk is blank 
            if chunk.strip():
                chunks.append(chunk.strip())
            
            # Next chunk
            
            start=end-self.chunk_overlap
        return chunks
    
    
    
    def process_document(self, file_path: str) -> List[str]:
        print(f"Processing document: {file_path}")
         
        text=self.read_document(file_path)
        if not text:
            print(f"Warning: No text extracted from {file_path}")
            return []
        
        
        chunks = self.create_chunks(text)
        
        print(f"Created {len(chunks)} chunks from {file_path}")
        return chunks
            
            
            

            
if __name__ == "__main__":
    processor = DocumentProcessor(chunk_size=1000, chunk_overlap=200)