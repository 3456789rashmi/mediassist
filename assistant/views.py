from django.shortcuts import render
from rest_framework.decorators import api_view, parser_classes
from rest_framework.parsers import MultiPartParser
from rest_framework.response import Response
from .models import Document
from .rag import ingest_document, answer_question


def index(request):
    return render(request, "assistant/index.html")


@api_view(['POST'])
@parser_classes([MultiPartParser])
def upload_document(request):
    file = request.FILES.get('file')
    if not file or not file.name.lower().endswith('.pdf'):
        return Response({"error": "Please upload a PDF file."}, status=400)
    doc = Document.objects.create(title=file.name, file=file)
    chunks = ingest_document(doc.id, doc.title, doc.file.path)
    return Response({"id": doc.id, "title": doc.title, "chunks_stored": chunks})


@api_view(['POST'])
def ask(request):
    question = (request.data.get("question") or "").strip()
    if not question:
        return Response({"error": "Question is required."}, status=400)
    try:
        return Response(answer_question(question))
    except Exception as e:
        return Response({"error": str(e)}, status=500)