import java.nio.file.Path;
import java.nio.charset.StandardCharsets;
import java.io.*;
import java.util.Base64;
import org.apache.lucene.analysis.en.EnglishAnalyzer;
import org.apache.lucene.index.*;
import org.apache.lucene.search.*;
import org.apache.lucene.search.similarities.BM25Similarity;
import org.apache.lucene.store.FSDirectory;
import org.apache.lucene.util.QueryBuilder;

class WikiSearch {
    public static void main(String[] args) throws Exception {
        try(var dir=FSDirectory.open(Path.of(args[0]));
            var reader=DirectoryReader.open(dir);
            var analyzer=new EnglishAnalyzer();
            var input=new BufferedReader(new InputStreamReader(System.in,StandardCharsets.UTF_8))) {
            var search=new IndexSearcher(reader);
            search.setSimilarity(new BM25Similarity(.9f,.4f));
            var builder=new QueryBuilder(analyzer);
            System.out.println("ready "+reader.numDocs());
            String line;
            while ((line=input.readLine())!=null) {
                String[] fields=line.split(" ",2);
                int top=Integer.parseInt(fields[0]);
                String text=new String(Base64.getDecoder().decode(fields[1]),StandardCharsets.UTF_8);
                var query=builder.createBooleanQuery("contents",text);
                StringBuilder result=new StringBuilder();
                if(query!=null) {
                    for (var hit:search.search(query,top).scoreDocs) {
                        String id=reader.storedFields().document(hit.doc).get("id");
                        if(id==null) throw new IOException("Index missing id");
                        result.append(id).append(":").append(hit.score).append(" ");
                    }
                }
                System.out.println(result);
            }
        }
    }
}
