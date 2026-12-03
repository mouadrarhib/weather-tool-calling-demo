import { useState } from 'react'
import axios from 'axios'
import Markdown from 'react-markdown'

export default function App() {
  const [question, setQuestion] = useState('')
  const [answer, setAnswer] = useState('')
  const [passages, setPassages] = useState([])
  const [isLoading, setIsLoading] = useState(false)

  async function handleSubmit(event) {
    event.preventDefault()

    const trimmedQuestion = question.trim()
    if (isLoading || !trimmedQuestion) return

    setIsLoading(true)
    setAnswer('')
    setPassages([])

    try {
      const { data } = await axios.post('/api/ask', {
        question: trimmedQuestion,
        location: 'Casablanca',
      })

      setAnswer(data.answer)
      setPassages(data.passages)
    } catch (error) {
      console.error('Failed to call /api/ask:', error)
      setAnswer('Could not get an answer. Please try again.')
    } finally {
      setIsLoading(false)
    }
  }

  return (
    <main className="min-h-screen bg-slate-100 px-4 py-16 text-slate-900 sm:py-24">
      <section className="mx-auto max-w-xl rounded-2xl bg-white p-6 shadow-sm ring-1 ring-slate-200 sm:p-8">
        <h1 className="text-2xl font-semibold tracking-tight">
          Rental Policy Assistant
        </h1>

        <form onSubmit={handleSubmit} className="mt-6 space-y-3">
          <label htmlFor="question" className="block text-sm font-medium">
            Your question
          </label>

          <textarea
            id="question"
            value={question}
            onChange={(event) => setQuestion(event.target.value)}
            rows={4}
            placeholder="What is the cancellation fee?"
            required
            className="block w-full rounded-xl border border-slate-300 px-4 py-3 focus:border-blue-600 focus:outline-none focus:ring-2 focus:ring-blue-200"
          />

          <button
            type="submit"
            disabled={isLoading || !question.trim()}
            className="rounded-lg bg-blue-700 px-5 py-2.5 text-sm font-semibold text-white hover:bg-blue-800 disabled:cursor-not-allowed disabled:opacity-50"
          >
            {isLoading ? 'Asking…' : 'Ask'}
          </button>
        </form>

        {answer && (
          <div
            role="status"
            className="mt-6 space-y-3 rounded-lg bg-slate-50 p-4 text-sm leading-relaxed [&_ul]:list-disc [&_ul]:pl-5"
          >
            <Markdown>{answer}</Markdown>
          </div>
        )}

        {passages.length > 0 && (
          <section className="mt-6">
            <h2 className="text-sm font-semibold">Sources</h2>

            <ul className="mt-2 space-y-2">
              {passages.map((passage) => (
                <li key={passage.id}>
                  <details className="rounded-lg border border-slate-200 p-3 text-sm">
                    <summary className="cursor-pointer font-medium">
                      {passage.source} · Page {passage.page}
                    </summary>

                    <p className="mt-2 whitespace-pre-wrap text-slate-700">
                      {passage.text}
                    </p>
                  </details>
                </li>
              ))}
            </ul>
          </section>
        )}
      </section>
    </main>
  )
}