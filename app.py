import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from flask import Flask,render_template,request
import PyPDF2
import re

app = Flask(__name__)
@app.route('/',methods=['GET','POST'])
def home():
    if request.method == 'POST':
        job_description  = request.form.get('job_description') or ''
        job_lower = job_description.lower()
        files = request.files.getlist('resumes')
        if len(files) >50:
            return "Max 50 at a Time! , You have uploaded " + str(len(files)) + " resumes!!"
        resume_texts = []
        filenames = []
        for file in files:
            resume_text = ""
            if file and file.filename.endswith('.pdf'):
                reader = PyPDF2.PdfReader(file)
                for page in reader.pages:
                    resume_text +=page.extract_text() or ""
            elif file:
                resume_text = file.read().decode('utf-8',errors='ignore')
            resume_texts.append(resume_text)
            filenames.append(file.filename)

        vectorizer = TfidfVectorizer()
        vector = vectorizer.fit_transform([job_description]+resume_texts).toarray()
        job_vector = vector[0]
        resume_vector = vector[1:]
        results = []
        for i,r in enumerate(resume_vector):
            score = (r @ job_vector)/(np.linalg.norm(r)*np.linalg.norm(job_vector))
            score = 0 if str(score) == 'nan' else round(float(score)*100)
            custom_stop = {'want','need','year','years','experience','candidate','role','work','job','using','use','5'}
            keep_short = {'c','cpp','c++','go','r','sql','java','ai','ml'}
            job_words = set(w for w in re.findall(r'\w+',job_lower) if w.isalpha() and len(w)>=3 or w in keep_short)
            resume_words = set(w for w in re.findall(r'\w+',resume_texts[i].lower()) if w.isalpha() and (len(w)>=3) or  w in keep_short)
            skills = {'python','java','c','cpp','c++','html','css','javascript','typescript','react','angular','vue','node','nodejs','express','flask','django','fastapi','sql','mysql','postgresql','mongodb','sqlite','oracle','php','laravel','ruby','rails','go','golang','rust','swift','kotlin','dart','flutter','android','ios','ai','ml','machine','learning','deep','tensorflow','pytorch','pandas','numpy','scikit','data','analysis','excel','power','tableau','aws','azure','gcp','docker','kubernetes','jenkins','git','github','linux','bash','devops','cybersecurity','networking','testing','selenium','figma','photoshop','ui','ux','wordpress','seo','marketing','communication','leadership','project','management','agile','scrum'}
            missing = sorted(list((job_words-resume_words)-set(ENGLISH_STOP_WORDS)- custom_stop & skills))
            results.append({"name": filenames[i],"score":score,"missing":missing})

        results = sorted(results,key=lambda x: x['score'],reverse=True)
        return render_template('index.html',results=results)
    return render_template('index.html')
if __name__ == '__main__':
    app.run(debug=True)



