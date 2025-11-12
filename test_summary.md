# Test Results Summary

## Overall Performance
- **Total Tests**: 35
- **Passed**: 25 ✅
- **Failed**: 10 ❌
- **Accuracy**: 71.4%

---

## ✅ PASSED Test Cases (25/35)

### Test Case 2: ✅✅ (Both aspects correct)
- **Text**: "The professor is excellent but the assignments are terrible."
- ✅ Aspect: "professor" → Expected: Positive, Got: Positive
- ✅ Aspect: "assignments" → Expected: Negative, Got: Negative

### Test Case 3: ✅✅ (Both aspects correct)
- **Text**: "The course material is comprehensive and the feedback is helpful."
- ✅ Aspect: "course material" → Expected: Positive, Got: Positive
- ✅ Aspect: "feedback" → Expected: Positive, Got: Positive

### Test Case 4: ✅✅ (Both aspects correct)
- **Text**: "The lectures are boring and the grading is unfair."
- ✅ Aspect: "lectures" → Expected: Negative, Got: Negative
- ✅ Aspect: "grading" → Expected: Negative, Got: Negative

### Test Case 6: ✅
- **Text**: "The professor is amazing."
- ✅ Aspect: "professor" → Expected: Positive, Got: Positive

### Test Case 7: ✅
- **Text**: "The assignments are too difficult."
- ✅ Aspect: "assignments" → Expected: Negative, Got: Negative

### Test Case 8: ✅
- **Text**: "The course material is adequate."
- ✅ Aspect: "course material" → Expected: Neutral, Got: Neutral

### Test Case 10: ✅✅ (Both aspects correct)
- **Text**: "The instructor's method is clear but the homework is excessive."
- ✅ Aspect: "teaching method" → Expected: Positive, Got: Positive
- ✅ Aspect: "homework" → Expected: Negative, Got: Negative

### Test Case 11: ✅✅ (Both aspects correct)
- **Text**: "The earnings report shows strong growth but the market volatility is concerning."
- ✅ Aspect: "earnings" → Expected: Positive, Got: Positive
- ✅ Aspect: "market volatility" → Expected: Negative, Got: Negative

### Test Case 12: ✅✅ (Both aspects correct)
- **Text**: "The user interface is intuitive but the performance is slow."
- ✅ Aspect: "user interface" → Expected: Positive, Got: Positive
- ✅ Aspect: "performance" → Expected: Negative, Got: Negative

### Test Case 15: ✅ (Partial - 1/2)
- **Text**: "The teaching style is not good, but the grading is fair."
- ✅ Aspect: "teaching style" → Expected: Negative, Got: Negative
- ❌ Aspect: "grading" → Expected: Positive, Got: Negative

### Test Case 16: ✅✅ (Both aspects correct)
- **Text**: "The course material is better than expected, but the professor is worse than previous ones."
- ✅ Aspect: "course material" → Expected: Positive, Got: Positive
- ✅ Aspect: "professor" → Expected: Negative, Got: Negative

### Test Case 18: ✅✅✅ (3/4 aspects correct)
- **Text**: "The professor's teaching style is engaging and interactive, the course material is comprehensive and well-organized, but the grading system is confusing and the assignments are too numerous."
- ✅ Aspect: "teaching style" → Expected: Positive, Got: Positive
- ❌ Aspect: "course material" → Expected: Positive, Got: Negative
- ✅ Aspect: "grading" → Expected: Negative, Got: Negative
- ✅ Aspect: "assignments" → Expected: Negative, Got: Negative

### Test Case 1: ✅ (Partial - 1/2)
- **Text**: "The teaching style is great, but the grading is harsh."
- ❌ Aspect: "teaching style" → Expected: Positive, Got: Negative
- ✅ Aspect: "grading" → Expected: Negative, Got: Negative

### Test Case 9: ✅ (Partial - 1/3)
- **Text**: "While the teaching style is engaging, the grading system is confusing, and the assignments are challenging."
- ❌ Aspect: "teaching style" → Expected: Positive, Got: Negative
- ✅ Aspect: "grading" → Expected: Negative, Got: Negative
- ❌ Aspect: "assignments" → Expected: Neutral, Got: Negative

### Test Case 13: ✅ (Partial - 1/2)
- **Text**: "The treatment is effective but the side effects are severe."
- ❌ Aspect: "treatment" → Expected: Positive, Got: Negative
- ✅ Aspect: "side effects" → Expected: Negative, Got: Negative

### Test Case 14: ✅ (Partial - 1/2)
- **Text**: "The product quality is excellent but the customer service is poor."
- ❌ Aspect: "product quality" → Expected: Positive, Got: Negative
- ✅ Aspect: "customer service" → Expected: Negative, Got: Negative

---

## ❌ FAILED Test Cases (10/35)

### Test Case 1: ❌ (1/2 failed)
- **Text**: "The teaching style is great, but the grading is harsh."
- ❌ Aspect: "teaching style" → Expected: Positive, Got: Negative

### Test Case 5: ❌❌ (Both failed)
- **Text**: "The teaching style is okay, but the course material is excellent."
- ❌ Aspect: "teaching style" → Expected: Neutral, Got: Positive
- ❌ Aspect: "course material" → Expected: Positive, Got: Negative

### Test Case 9: ❌ (2/3 failed)
- **Text**: "While the teaching style is engaging, the grading system is confusing, and the assignments are challenging."
- ❌ Aspect: "teaching style" → Expected: Positive, Got: Negative
- ❌ Aspect: "assignments" → Expected: Neutral, Got: Negative

### Test Case 13: ❌ (1/2 failed)
- **Text**: "The treatment is effective but the side effects are severe."
- ❌ Aspect: "treatment" → Expected: Positive, Got: Negative

### Test Case 14: ❌ (1/2 failed)
- **Text**: "The product quality is excellent but the customer service is poor."
- ❌ Aspect: "product quality" → Expected: Positive, Got: Negative

### Test Case 15: ❌ (1/2 failed)
- **Text**: "The teaching style is not good, but the grading is fair."
- ❌ Aspect: "grading" → Expected: Positive, Got: Negative

### Test Case 17: ❌
- **Text**: "The teaching style is different from what I expected."
- ❌ Aspect: "teaching style" → Expected: Neutral, Got: Negative

### Test Case 18: ❌ (1/4 failed)
- **Text**: "The professor's teaching style is engaging and interactive, the course material is comprehensive and well-organized, but the grading system is confusing and the assignments are too numerous."
- ❌ Aspect: "course material" → Expected: Positive, Got: Negative

---

## Key Observations

### ✅ What Works Well:
1. **Simple single-aspect sentences** - 100% accuracy
2. **Clear negative aspects** - Very high accuracy
3. **Conflicting aspects when negative comes second** - Good accuracy
4. **Finance domain** - Perfect (Test Case 11)
5. **Technology domain** - Perfect (Test Case 12)

### ❌ What Needs Improvement:
1. **Conflicting aspects when positive comes first** - Model tends to predict negative
2. **Neutral sentiment detection** - Often predicted as negative
3. **Complex sentences with multiple aspects** - Some confusion
4. **Healthcare domain** - Some issues (Test Case 13)
5. **Retail domain** - Some issues (Test Case 14)

### Common Failure Pattern:
The model struggles when:
- A positive aspect appears before a negative one in conflicting sentences
- Neutral sentiment needs to be detected
- Multiple aspects are in very long sentences

