// Hand-written demo inputs, one per expected verdict. Fictional names and numbers.

export interface Example {
  label: string;
  text: string;
}

export const EXAMPLES: Example[] = [
  {
    label: "Scam offer",
    text:
      "Congratulations! You are selected for Work From Home Data Entry job. " +
      "Salary Rs 45,000 per week, no interview needed. Pay one-time registration fee " +
      "of Rs 1,999 today to confirm your seat. Contact HR Priya on WhatsApp " +
      "+91 98765 43210 or mail hr.selection.desk@gmail.com. Offer valid only for 24 hours!",
  },
  {
    label: "Suspicious message",
    text:
      "Hello, we saw your profile on a job portal. We are hiring back office executives " +
      "for an MNC, good salary and immediate joining. Send your resume along with a copy " +
      "of your Aadhaar and PAN card to recruit.team.hr@gmail.com for further process.",
  },
  {
    label: "Legit job post",
    text:
      "Backend Engineer (Python), Pune, hybrid. Our logistics platform team is looking " +
      "for an engineer with 3+ years of experience in Python, PostgreSQL and REST APIs. " +
      "You will design services, review code and share on-call duties. The process is a " +
      "recruiter call, two technical interviews and a conversation with the hiring manager. " +
      "Apply through the careers page on our website.",
  },
];
