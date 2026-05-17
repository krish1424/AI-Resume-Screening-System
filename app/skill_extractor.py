SKILLS = [
    'Python',
    'SQL',
    'MachineLearning',
    'DeepLearning',
    'PowerBI',
    'Tableau',
    'Java',
    'React',
    'NodeJS',
    'Django',
    'Flask',
    'TensorFlow'
]


def extract_skills(text):

    found_skills = []

    for skill in SKILLS:

        if skill.lower() in text.lower():
            found_skills.append(skill)

    return found_skills