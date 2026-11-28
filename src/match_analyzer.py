
import re


SKILL_ALIASES = {
    # IT and Software Development
    "Python": ["python"],
    "Java": ["java"],
    "JavaScript": ["javascript"],
    "HTML": ["html"],
    "CSS": ["css"],
    "C++": ["c++"],
    "SQL": ["sql", "structured query language"],
    "Git": ["git", "github"],
    "REST API": ["rest api", "restful api"],
    "Django": ["django"],
    "Flask": ["flask"],
    "React": ["react", "reactjs"],
    "Cloud Computing": ["cloud computing"],
    "AWS": ["aws", "amazon web services"],
    "Linux": ["linux"],

    # Data Analytics
    "Excel": ["excel", "microsoft excel"],
    "Power BI": ["power bi", "powerbi"],
    "Tableau": ["tableau"],
    "Pandas": ["pandas"],
    "NumPy": ["numpy"],
    "Data Analysis": ["data analysis", "data analytics"],
    "Data Visualization": ["data visualization"],
    "Statistics": ["statistics", "statistical analysis"],
    "Machine Learning": ["machine learning"],
    "SQL Reporting": ["sql reporting"],

    # Human Resources
    "Recruitment": ["recruitment", "talent acquisition"],
    "HR Operations": ["hr operations"],
    "Payroll": ["payroll"],
    "Onboarding": ["onboarding", "employee onboarding"],
    "Employee Engagement": ["employee engagement"],
    "HR Management": ["human resource management", "hr management"],
    "Performance Management": ["performance management"],
    "HRIS": ["hris", "human resource information system"],
    "Interview Coordination": ["interview coordination"],

    # Finance and Accounting
    "Accounting": ["accounting"],
    "Financial Analysis": ["financial analysis"],
    "Bookkeeping": ["bookkeeping"],
    "Taxation": ["taxation", "tax compliance"],
    "Auditing": ["auditing", "audit"],
    "Accounts Payable": ["accounts payable"],
    "Accounts Receivable": ["accounts receivable"],
    "Bank Reconciliation": ["bank reconciliation"],
    "Financial Reporting": ["financial reporting"],

    # Healthcare
    "Healthcare": ["healthcare", "health care"],
    "Medical Billing": ["medical billing"],
    "Medical Coding": ["medical coding"],
    "Patient Care": ["patient care"],
    "Hospital Administration": ["hospital administration"],
    "Patient Coordination": ["patient coordination"],
    "Insurance Claims": ["insurance claims"],
    "Billing": ["billing"],

    # Marketing and Sales
    "Digital Marketing": ["digital marketing"],
    "SEO": ["seo", "search engine optimization"],
    "Social Media Marketing": ["social media marketing"],
    "Content Writing": ["content writing"],
    "Market Research": ["market research"],
    "Lead Generation": ["lead generation"],
    "Sales": ["sales"],
    "Customer Relationship Management": ["customer relationship management", "crm"],

    # General Professional Skills
    "Communication": ["communication"],
    "Problem Solving": ["problem solving"],
    "Teamwork": ["teamwork", "team work"],
    "Leadership": ["leadership"],
    "Time Management": ["time management"],
    "Project Management": ["project management"],
    "Customer Service": ["customer service"],
    "Documentation": ["documentation"],
}

def contains_skill(text, keyword):
    pattern = r"(?<!\w)" + re.escape(keyword) + r"(?!\w)"
    return re.search(pattern, text, re.IGNORECASE) is not None

def extract_skills(text):
    found_skills = set()

    if not text:
        return found_skills

    for skill, aliases in SKILL_ALIASES.items():
        for alias in aliases:
            if contains_skill(text, alias):
                found_skills.add(skill)
                break

    return found_skills

def analyze_skill_match(resume_text, jd_text):
    resume_skills = extract_skills(resume_text)
    required_skills = extract_skills(jd_text)

    matched_skills = resume_skills & required_skills
    missing_skills = required_skills - resume_skills
    additional_skills = resume_skills - required_skills

    if required_skills:
        match_score = round(
            len(matched_skills) / len(required_skills) * 100, 2
        )
    else:
        match_score = None

    return {
        "match_score": match_score,
        "resume_skills": sorted(resume_skills),
        "required_skills": sorted(required_skills),
        "matched_skills": sorted(matched_skills),
        "missing_skills": sorted(missing_skills),
        "additional_skills": sorted(additional_skills),
    }