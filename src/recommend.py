def get_recommendations(data):
    recs = []

    if data['training_hours'] < 40:
        recs.append("Increase training hours")

    if data['attendance'] < 0.8:
        recs.append("Improve attendance")

    if data['feedback_score'] < 3:
        recs.append("Improve peer feedback")

    if data['work_hours'] > 10:
        recs.append("Reduce burnout risk")

    return recs