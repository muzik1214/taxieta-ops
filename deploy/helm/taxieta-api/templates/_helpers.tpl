{{- define "taxieta.fullname" -}}
{{- if .Values.ingress.canary.enabled -}}{{ .Release.Name }}-canary{{- else -}}{{ .Release.Name }}{{- end -}}
{{- end -}}
{{- define "taxieta.labels" -}}
app.kubernetes.io/name: taxieta-api
app.kubernetes.io/instance: {{ include "taxieta.fullname" . }}
app.kubernetes.io/version: {{ .Values.image.tag | quote }}
taxieta/model-alias: {{ .Values.model.alias }}
{{- end -}}
